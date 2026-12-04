"""
Database Builder: Topology -> Tiling -> Crease Pattern -> Folding Tree

This script syncs unprocessed topologies from the source database, runs them through 
the exact solver pipeline, and stores the resulting frozen tilings and eigenvalue 
embeddings in a new database.

Status Flags in Topology table:
0 = Pending
1 = Success (Tiling added)
2 = Timeout (Failed to solve within time limit)
3 = CP Error (Failed during CP generation, folding, or eigenvalue extraction)
"""

import json
import time
import os
import multiprocessing as mp
import pickle
import numpy as np
import networkx as nx
import mmh3

from wakepy import keep
from sqlalchemy import create_engine, Column, Integer, LargeBinary, ForeignKey, BigInteger, func
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy.dialects.sqlite import insert

# Pipeline Imports
from src.engine.topology2tiling import solve_tiling, export_frozen_blob, canonicalize_tiling_geometry
from src.engine.tiling2cp import load_frozen_blob, build_crease_pattern, add_hinges
from src.engine.fold225 import cp_to_fold

# =============================================================================
# DATABASE SCHEMAS
# =============================================================================
SourceBase = declarative_base()
DestBase = declarative_base()

class SourceState(SourceBase):
    __tablename__ = 'states'
    id = Column(Integer, primary_key=True)
    binary_state = Column(LargeBinary, nullable=False, unique=True)

class Topology(DestBase):
    __tablename__ = 'topologies'
    id = Column(Integer, primary_key=True)
    binary_state = Column(LargeBinary, nullable=False, unique=True)
    status = Column(Integer, default=0) # 0: Pending, 1: Success, 2: Timeout, 3: CP Error
    
    tilings = relationship("Tiling", back_populates="topology")

class Tiling(DestBase):
    __tablename__ = 'tilings'
    id = Column(Integer, primary_key=True)
    topology_id = Column(Integer, ForeignKey('topologies.id'), nullable=False)
    hashed_tiling = Column(BigInteger, unique=True, index=True)
    tiling_blob = Column(LargeBinary, nullable=False)
    embedding = Column(LargeBinary, nullable=False)
    
    topology = relationship("Topology", back_populates="tilings")

# =============================================================================
# EDGE DECOMPRESSION UTILS (Embedded for worker stability)
# =============================================================================
def get_ordered_internal_edges(N):
    edges = []
    for i in range(N):
        for j in range(1, N):
            edges.append(tuple(sorted(((i, j), (i+1, j)))))
            edges.append(tuple(sorted(((j, i), (j, i+1)))))
    for x in range(N):
        for y in range(N):
            edges.append(tuple(sorted(((x, y), (x+1, y+1)))))
            edges.append(tuple(sorted(((x+1, y), (x, y+1)))))
    return sorted(edges)

def get_boundary_edges(N):
    return [tuple(sorted(((i, 0), (i+1, 0)))) for i in range(N)] + \
           [tuple(sorted(((i, N), (i+1, N)))) for i in range(N)] + \
           [tuple(sorted(((0, i), (0, i+1)))) for i in range(N)] + \
           [tuple(sorted(((N, i), (N, i+1)))) for i in range(N)]

def decompress_edges(binary_blob, N):
    ordered_edges = get_ordered_internal_edges(N)
    num_bits = len(ordered_edges)
    val = int.from_bytes(binary_blob, byteorder='big')
    bit_string = bin(val)[2:].zfill(num_bits)
    
    edges = []
    for i, bit in enumerate(bit_string):
        if bit == '1':
            edges.append(ordered_edges[i])
    edges.extend(get_boundary_edges(N))
    return edges

# =============================================================================
# MULTIPROCESSING: THE PIPELINE WORKER
# =============================================================================
def clean_tree_for_storage(tree):
    tree.graph.clear()
    for n in tree.nodes():
        tree.nodes[n].clear()
    for u, v, data in tree.edges(data=True):
        raw_length = data.get('length', 1.0)
        clean_length = float(raw_length)
        data.clear()
        data['length'] = clean_length
    return tree

def process_topology_task(topo_id, binary_state, n_val, symmetry_val, time_lim, diversity_threshold, num_solutions):
    try:
        edges = decompress_edges(binary_state, n_val)
        G_raw = nx.Graph()
        G_raw.add_edges_from(edges)
        pos = {node: node for node in G_raw.nodes()}
        nx.set_node_attributes(G_raw, pos, 'pos')
        
        outputs = solve_tiling(
            G_raw, symmetry=symmetry_val, N=n_val, verbose=False, 
            time_limit=time_lim, diversity_threshold=diversity_threshold, num_solutions=num_solutions
        )
        
        if outputs is None or len(outputs) == 0:
            return (topo_id, 2, []) # STATUS 2: Timeout / Empty List
            
        success_tilings = []
        for out in outputs:
            G_solved, pos_init, pos_solved_exact, faces, n2i = out
            raw_canonical_tuple = canonicalize_tiling_geometry(G_solved, pos_solved_exact, n_val)
            tiling_hash = mmh3.hash64(pickle.dumps(raw_canonical_tuple), signed=True)[0]
            blob_dict = export_frozen_blob(G_solved, pos_solved_exact, n2i, faces)
            
            try:
                loaded_G, loaded_pos, loaded_faces = load_frozen_blob(blob_dict)
                cp = build_crease_pattern(loaded_G, loaded_pos, loaded_faces, N=n_val)
                cp = add_hinges(cp)
                
                fold = cp_to_fold(cp)
                tree = fold.get_tree_and_packing()[0]
                clean_tree = clean_tree_for_storage(tree)
                blob_bytes = pickle.dumps(blob_dict, protocol=pickle.HIGHEST_PROTOCOL)
                tree_bytes = pickle.dumps(clean_tree, protocol=pickle.HIGHEST_PROTOCOL)
                
                success_tilings.append({
                    "tiling_hash": tiling_hash,
                    "blob_bytes": blob_bytes,
                    "embedding_bytes": tree_bytes
                })
            except Exception:
                continue
        
        if not success_tilings:
            return (topo_id, 3, []) # STATUS 3: ALL tilings failed CP generation
            
        return (topo_id, 1, success_tilings) # STATUS 1: Success
        
    except Exception:
        return (topo_id, 3, [])

def worker_wrapper(topo_id, binary_state, n_val, symmetry_val, time_lim, diversity_threshold, num_solutions, return_dict):
    res = process_topology_task(topo_id, binary_state, n_val, symmetry_val, time_lim, diversity_threshold, num_solutions)
    return_dict[topo_id] = res

# =============================================================================
# STATS & WORKER POOL ORCHESTRATION
# =============================================================================
def _load_prior_elapsed(stats_filepath):
    if os.path.exists(stats_filepath):
        try:
            with open(stats_filepath, "r") as f:
                return float(json.load(f).get("total_elapsed_sec", 0.0))
        except Exception:
            return 0.0
    return 0.0
def _write_tiling_stats(dest_session, stats_filepath, total_elapsed_sec, status_override=None):
    status_rows = dest_session.query(Topology.status, func.count(Topology.id)).group_by(Topology.status).all()
    counts = {s: c for s, c in status_rows}

    pending_topos = counts.get(0, 0)
    success_topos = counts.get(1, 0)
    timeout_topos = counts.get(2, 0)
    error_topos = counts.get(3, 0)

    total_topos = pending_topos + success_topos + timeout_topos + error_topos
    evaluated_topos = success_topos + timeout_topos + error_topos
    total_tilings = dest_session.query(func.count(Tiling.id)).scalar() or 0

    avg_sec_per_tiling = (total_elapsed_sec / total_tilings) if total_tilings > 0 else 0.0
    tilings_per_sec = (total_tilings / total_elapsed_sec) if total_elapsed_sec > 0 else 0.0

    denom = evaluated_topos if evaluated_topos > 0 else 1

    if total_topos > 0 and pending_topos == 0:
        status = "complete"
    elif status_override is not None:
        status = status_override
    else:
        status = "running"

    stats = {
        "status": status,
        "total_topologies": total_topos,
        "evaluated_topologies": evaluated_topos,
        "pending_topologies": pending_topos,
        "success_topologies": success_topos,
        "milp_timeout_topologies": timeout_topos,
        "other_error_topologies": error_topos,
        "success_rate": round(success_topos / denom, 6),
        "milp_timeout_rate": round(timeout_topos / denom, 6),
        "other_error_rate": round(error_topos / denom, 6),
        "total_unique_tilings": total_tilings,
        "total_elapsed_sec": round(total_elapsed_sec, 3),
        "avg_sec_per_tiling": round(avg_sec_per_tiling, 6),
        "tilings_per_sec": round(tilings_per_sec, 3),
    }

    with open(stats_filepath, "w") as f:
        json.dump(stats, f, indent=2)
def _run_tiling_worker_pool(
    dest_session, topologies_list, N, symmetry, time_limit, external_timeout,
    diversity_threshold, num_solutions, stats_filepath, prior_elapsed=0.0,
    update_interval=50, label="Main", deadline=None
):
    total_pending = len(topologies_list)
    if total_pending == 0:
        return prior_elapsed

    num_workers = max(1, mp.cpu_count() - 2)
    print(f"[{label}] Spinning up {num_workers} parallel workers for {total_pending} topologies...")

    t0 = time.time()
    processed_count = 0
    success_count = 0
    timeout_count = 0
    error_count = 0
    next_stats_threshold = update_interval
    deadline_notified = False

    manager = mp.Manager()
    return_dict = manager.dict()

    active_processes = {}
    pending_iter = iter(topologies_list)

    while True:
        time_up = (deadline is not None and time.time() >= deadline)
        if time_up and not deadline_notified:
            print(f"\n[{label}] Time limit reached. Waiting for {len(active_processes)} active worker(s) to finish...")
            deadline_notified = True

        # Only spawn new workers if we haven't hit the deadline
        while not time_up and len(active_processes) < num_workers:
            try:
                topo = next(pending_iter)
                p = mp.Process(target=worker_wrapper, args=(
                    topo.id, topo.binary_state, N, symmetry, time_limit,
                    diversity_threshold, num_solutions, return_dict
                ))
                p.start()
                active_processes[topo.id] = (p, time.time())
            except StopIteration:
                break

        if not active_processes:
            break

        current_time = time.time()
        for topo_id in list(active_processes.keys()):
            if topo_id not in active_processes:
                continue

            p, start_time = active_processes[topo_id]

            if not p.is_alive():
                p.join()
                active_processes.pop(topo_id, None)
                processed_count += 1

                res = return_dict.pop(topo_id, None)
                if res is not None:
                    res_topo_id, status, tilings_data = res
                    dest_session.query(Topology).filter(Topology.id == res_topo_id).update({"status": status})

                    if status == 1:
                        tiling_inserts = []
                        seen_hashes = set()
                        for t_data in tilings_data:
                            h = t_data["tiling_hash"]
                            if h not in seen_hashes:
                                seen_hashes.add(h)
                                tiling_inserts.append({
                                    "topology_id": res_topo_id,
                                    "hashed_tiling": h,
                                    "tiling_blob": t_data["blob_bytes"],
                                    "embedding": t_data["embedding_bytes"]
                                })

                        if tiling_inserts:
                            try:
                                stmt = insert(Tiling).values(tiling_inserts).on_conflict_do_nothing(index_elements=['hashed_tiling'])
                                dest_session.execute(stmt)
                                success_count += 1
                            except Exception as e:
                                print(f"\nDB Error on Topo {res_topo_id}: {e}")
                                dest_session.query(Topology).filter(Topology.id == res_topo_id).update({"status": 3})
                                error_count += 1
                    elif status == 2:
                        timeout_count += 1
                    elif status == 3:
                        error_count += 1
                else:
                    dest_session.query(Topology).filter(Topology.id == topo_id).update({"status": 3})
                    error_count += 1

            elif current_time - start_time > external_timeout:
                p.terminate()
                p.join()
                active_processes.pop(topo_id, None)
                processed_count += 1
                timeout_count += 1
                dest_session.query(Topology).filter(Topology.id == topo_id).update({"status": 2})

        if processed_count % 20 == 0 or len(active_processes) == 0:
            dest_session.commit()
            elapsed = time.time() - t0
            rate = processed_count / elapsed if elapsed > 0 else 0
            print(f"[{label}] Progress: [{processed_count}/{total_pending}] | Rate: {rate:.1f} it/s | "
                  f"Success: {success_count} | Timeouts: {timeout_count} | Errors: {error_count}    ", end='\r')

        if processed_count >= next_stats_threshold:
            dest_session.commit()
            _write_tiling_stats(dest_session, stats_filepath, prior_elapsed + (time.time() - t0))
            while next_stats_threshold <= processed_count:
                next_stats_threshold += update_interval

        time.sleep(0.05)

    dest_session.commit()
    total_elapsed = prior_elapsed + (time.time() - t0)
    final_override = "time_limit_reached" if deadline_notified else None
    _write_tiling_stats(dest_session, stats_filepath, total_elapsed, status_override=final_override)
    print(f"\n[{label}] Stopped! Processed: {processed_count} | Success: {success_count} | Timeouts: {timeout_count} | Errors: {error_count}")
    return total_elapsed
# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def build_tilings_db(
    N,
    symmetry,
    time_limit=30,
    external_timeout=35,
    diversity_threshold=4,
    num_solutions=10,
    retry_config=None,
    update_interval=50,
    max_runtime_sec=None
):
    print(f"\n=== Tiling Pipeline Initializing (N={N}, Symmetry={symmetry}) ===")
    if max_runtime_sec is not None:
        print(f"Time limit set: {max_runtime_sec}s (active workers will finish cleanly)")

    deadline = (time.time() + max_runtime_sec) if max_runtime_sec is not None else None

    storage_dir = "database/tilings/storage"
    os.makedirs(storage_dir, exist_ok=True)

    src_db_uri = f"sqlite:///{storage_dir}/topologies_{N}_{symmetry}.db"
    dest_db_uri = f"sqlite:///{storage_dir}/tilings_{N}_{symmetry}.db"
    stats_filepath = os.path.join(storage_dir, f"stats_{N}_{symmetry}_tilings.json")

    src_engine = create_engine(src_db_uri)
    SrcSession = sessionmaker(bind=src_engine)
    src_session = SrcSession()

    dest_engine = create_engine(dest_db_uri)
    DestBase.metadata.create_all(dest_engine)
    DestSession = sessionmaker(bind=dest_engine)
    dest_session = DestSession()

    print("Syncing topologies from source database...")
    all_source_states = src_session.query(SourceState.id, SourceState.binary_state).yield_per(1000)

    sync_batch = []
    for s_id, s_bin in all_source_states:
        sync_batch.append({"id": s_id, "binary_state": s_bin, "status": 0})
        if len(sync_batch) >= 5000:
            stmt = insert(Topology).values(sync_batch).on_conflict_do_nothing(index_elements=['id'])
            dest_session.execute(stmt)
            sync_batch = []

    if sync_batch:
        stmt = insert(Topology).values(sync_batch).on_conflict_do_nothing(index_elements=['id'])
        dest_session.execute(stmt)

    dest_session.commit()
    print("Sync complete.")

    prior_elapsed = _load_prior_elapsed(stats_filepath)
    _write_tiling_stats(dest_session, stats_filepath, prior_elapsed)

    pending_topologies = dest_session.query(Topology.id, Topology.binary_state).filter(Topology.status == 0).all()
    if pending_topologies:
        prior_elapsed = _run_tiling_worker_pool(
            dest_session, pending_topologies, N, symmetry, time_limit, external_timeout,
            diversity_threshold, num_solutions, stats_filepath, prior_elapsed=prior_elapsed,
            update_interval=update_interval, label="Main", deadline=deadline
        )
    else:
        print("No pending (status=0) topologies found.")

    # Only run retries if we still have time remaining
    if retry_config is not None and (deadline is None or time.time() < deadline):
        retry_time_limit, retry_ext_timeout = retry_config
        timeout_topologies = dest_session.query(Topology.id, Topology.binary_state).filter(Topology.status == 2).all()
        if timeout_topologies:
            print(f"\n=== Retrying {len(timeout_topologies)} Timeouts (Limit={retry_time_limit}s, Ext={retry_ext_timeout}s) ===")
            prior_elapsed = _run_tiling_worker_pool(
                dest_session, timeout_topologies, N, symmetry, retry_time_limit, retry_ext_timeout,
                diversity_threshold, num_solutions, stats_filepath, prior_elapsed=prior_elapsed,
                update_interval=max(5, update_interval // 5), label="Retry", deadline=deadline
            )
        else:
            print("No timed-out (status=2) topologies found to retry.")

    final_override = "time_limit_reached" if (deadline is not None and time.time() >= deadline) else None
    _write_tiling_stats(dest_session, stats_filepath, prior_elapsed, status_override=final_override)

    src_session.close()
    dest_session.close()
    src_engine.dispose()
    dest_engine.dispose()


if __name__ == "__main__":
    mp.freeze_support()

    timelimit = 5 * 3600 

    # Queue of build configs to run sequentially overnight
    build_queue = [
        {"N": 4, "symmetry": "book", "time_limit": 30, "external_timeout": 35, "retry_config": None, "max_runtime_sec": timelimit},
        {"N": 4, "symmetry": "diag", "time_limit": 30, "external_timeout": 35, "retry_config": None, "max_runtime_sec": timelimit},
        # {"N": 4, "symmetry": "none", "time_limit": 30, "external_timeout": 35, "retry_config": None, "max_runtime_sec": THREE_HOURS},
    ]

    with keep.running():
        for cfg in build_queue:
            build_tilings_db(
                N=cfg["N"],
                symmetry=cfg["symmetry"],
                time_limit=cfg.get("time_limit", 30),
                external_timeout=cfg.get("external_timeout", 35),
                diversity_threshold=cfg.get("diversity_threshold", 4),
                num_solutions=cfg.get("num_solutions", 10),
                retry_config=cfg.get("retry_config", None),
                update_interval=50,
                max_runtime_sec=cfg.get("max_runtime_sec", None)
            )
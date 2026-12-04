"""
Guided Database Builder: Surrogate-Prioritized Topology -> Tiling -> Crease Pattern -> Folding Tree

Streams unseen topologies from topologies_{N}_{symmetry}.db, scores them with the
trained CWKS surrogate model against user query logs, and iteratively solves batches
in parallel using coverage-weighted query affinity in 10D PCA space.

Seamlessly resumes from any existing tilings_{N}_{symmetry}.db (including moved/renamed
guided DBs from experiment.py) and updates stats_{N}_{symmetry}_tilings.json.
"""

import ast
import json
import multiprocessing as mp
import os
import pickle
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sqlalchemy import create_engine, func, text
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import sessionmaker
from wakepy import keep

from database.models.train_surrogate import (
    TopologySurrogateMLP,
    get_device,
    num_internal_edges,
    unpack_binary_state,
)
from database.tilings.build_tilings import (
    DestBase,
    Tiling,
    Topology,
    process_topology_task,
)
from database.tilings.faiss_cache import DIMENSION, compute_wks_signature
from src.engine.tree import EIG_COUNT, RESOLUTION, extract_eigenvalues

# =============================================================================
# 1. QUERY LOG LOADING & CWKS EMBEDDING
# =============================================================================

def tree_to_cwks(tree) -> np.ndarray:
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)


def _parse_logged_tree(raw_val) -> nx.Graph:
    if isinstance(raw_val, str):
        try:
            data = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            data = json.loads(raw_val)
    else:
        data = raw_val

    if isinstance(data, dict):
        edges_key = "edges" if "edges" in data else ("links" if "links" in data else None)
        if edges_key is not None:
            G = nx.Graph()
            node_pos = {}
            for n in data.get("nodes", []):
                if isinstance(n, dict):
                    nid = n.get("id", n.get("name"))
                    G.add_node(nid)
                    if "x" in n and "y" in n:
                        node_pos[nid] = (float(n["x"]), float(n["y"]))
                else:
                    G.add_node(n)

            for e in data[edges_key]:
                if isinstance(e, dict):
                    u = e.get("source", e.get("u", e.get("from")))
                    v = e.get("target", e.get("v", e.get("to")))
                    if "length" in e:
                        length = float(e["length"])
                    elif "weight" in e:
                        length = float(e["weight"])
                    elif u in node_pos and v in node_pos:
                        length = float(np.hypot(node_pos[u][0] - node_pos[v][0], node_pos[u][1] - node_pos[v][1]))
                    else:
                        length = 1.0
                else:
                    u, v = e[0], e[1]
                    length = float(e[2]) if len(e) > 2 else 1.0

                if u is not None and v is not None and length > 0:
                    G.add_edge(u, v, length=length)
            return G

    elif isinstance(data, list):
        G = nx.Graph()
        for e in data:
            G.add_edge(e[0], e[1], length=float(e[2]) if len(e) > 2 else 1.0)
        return G

    raise ValueError("Unrecognized tree format")


def load_query_cwks(csv_path: str) -> np.ndarray:
    """Loads all valid logged user query trees and converts them to 64D CWKS."""
    df = pd.read_csv(csv_path)
    if "query tree" not in df.columns:
        raise ValueError(f"Expected 'query tree' column in {list(df.columns)}.")

    vecs = []
    skipped = 0
    for val in df["query tree"].dropna():
        try:
            G = _parse_logged_tree(val)
            if G.number_of_edges() < 2 or not nx.is_connected(G):
                skipped += 1
                continue
            vecs.append(tree_to_cwks(G))
        except Exception:
            skipped += 1

    if not vecs:
        raise ValueError("No valid trees could be parsed from 'query tree'.")

    arr = np.stack(vecs).astype(np.float32)
    if float(arr.max()) > 1.05:
        raise ValueError(
            f"Query CWKS out of [0, 1] range (max={arr.max():.2f}). "
            "Check compute_wks_signature in faiss_cache.py."
        )
    print(f"Embedded {len(arr):,} logged query trees (skipped {skipped:,}).", flush=True)
    return arr


# =============================================================================
# 2. MULTIPROCESSING WORKER POOL
# =============================================================================

def _guided_worker(topo_id, binary_state, N, symmetry, time_limit, diversity_threshold, num_solutions, return_dict):
    res = process_topology_task(
        topo_id=topo_id,
        binary_state=binary_state,
        n_val=N,
        symmetry_val=symmetry,
        time_lim=time_limit,
        diversity_threshold=diversity_threshold,
        num_solutions=num_solutions,
    )
    return_dict[topo_id] = res


def _solve_batch_parallel(
    batch_items,
    N,
    symmetry,
    time_limit=30,
    external_timeout=35,
    diversity_threshold=4,
    num_solutions=10,
    num_workers=None,
):
    if not batch_items:
        return {}, 0, 0

    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 2)

    manager = mp.Manager()
    return_dict = manager.dict()
    results = {}
    timeouts = 0
    fails = 0

    pending = iter(batch_items)
    active = {}

    while True:
        while len(active) < num_workers:
            try:
                tid, blob = next(pending)
                p = mp.Process(
                    target=_guided_worker,
                    args=(tid, blob, N, symmetry, time_limit, diversity_threshold, num_solutions, return_dict),
                )
                p.start()
                active[tid] = (p, time.time())
            except StopIteration:
                break

        if not active:
            break

        now = time.time()
        for tid in list(active.keys()):
            p, t_start = active[tid]
            if not p.is_alive():
                p.join()
                active.pop(tid)
                res = return_dict.pop(tid, None)
                if res is not None:
                    _, status, tilings_data = res
                    results[tid] = (status, tilings_data)
                    if status == 2:
                        timeouts += 1
                    elif status == 3:
                        fails += 1
                else:
                    results[tid] = (3, [])
                    fails += 1
            elif now - t_start > external_timeout:
                p.terminate()
                p.join()
                active.pop(tid)
                return_dict.pop(tid, None)
                results[tid] = (2, [])
                timeouts += 1

        time.sleep(0.05)

    return results, timeouts, fails


# =============================================================================
# 3. STATS JSON WRITER (COMPATIBLE WITH build_tilings.py)
# =============================================================================

def _write_tiling_stats(dest_session, stats_filepath, total_source_topos, status_override=None):
    status_rows = dest_session.query(Topology.status, func.count(Topology.id)).group_by(Topology.status).all()
    counts = {s: c for s, c in status_rows}

    success_topos = counts.get(1, 0)
    timeout_topos = counts.get(2, 0)
    error_topos = counts.get(3, 0)

    evaluated_topos = success_topos + timeout_topos + error_topos
    total_topos = max(total_source_topos, evaluated_topos)
    pending_topos = max(0, total_topos - evaluated_topos)
    total_tilings = dest_session.query(func.count(Tiling.id)).scalar() or 0

    denom = evaluated_topos if evaluated_topos > 0 else 1

    if total_topos > 0 and pending_topos == 0:
        status = "complete"
    elif status_override is not None:
        status = status_override
    else:
        status = "running"

    stats = {
        "status": status,
        "mode": "guided",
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
    }

    with open(stats_filepath, "w") as f:
        json.dump(stats, f, indent=2)


# =============================================================================
# 4. SURROGATE INFERENCE & CANDIDATE POOL STREAMING
# =============================================================================

@torch.no_grad()
def _project_blobs_to_pca(blobs: list, model, pca: PCA, N: int, device, batch_size: int = 8192) -> np.ndarray:
    if not blobs:
        return np.empty((0, pca.n_components_), dtype=np.float32)
    num_bits = num_internal_edges(N)
    X = np.stack([unpack_binary_state(b, num_bits) for b in blobs])
    preds = []
    for i in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[i : i + batch_size]).to(device)
        preds.append(model(bx).detach().cpu().numpy())
    return pca.transform(np.concatenate(preds, axis=0)).astype(np.float32)


def _load_surrogate_model(model_path: str, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = TopologySurrogateMLP(input_dim=ckpt["input_dim"], output_dim=ckpt["output_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def stream_unseen_candidates(
    topo_db_path: str,
    model,
    query_cwks: np.ndarray,
    N: int,
    device,
    exclude_ids: set,
    pool_size: int = 100000,
    chunk_size: int = 100000,
    batch_size: int = 8192,
    k: int = 15,
):
    """
    Streams topologies_{N}_{symmetry}.db in chunks, skips `exclude_ids`,
    and retains the top `pool_size` unseen candidates by query_affinity in 10D PCA space.
    """
    num_bits = num_internal_edges(N)

    pca = PCA(n_components=min(10, query_cwks.shape[1]))
    q_proj = pca.fit_transform(query_cwks)
    q_tree = cKDTree(q_proj)
    q_self_dists, _ = q_tree.query(q_proj, k=min(k + 1, len(q_proj)))
    sigma_q = float(np.median(q_self_dists[:, 1:])) + 1e-6

    engine = create_engine(f"sqlite:///file:{topo_db_path}?mode=ro&uri=true")
    best_scores = np.empty(0, dtype=np.float32)
    best_ids = np.empty(0, dtype=np.int64)
    best_blobs = []
    best_proj = np.empty((0, q_proj.shape[1]), dtype=np.float32)

    seen = 0
    with engine.connect().execution_options(stream_results=True) as conn:
        result = conn.execute(text("SELECT id, binary_state FROM states"))
        while True:
            rows = result.fetchmany(chunk_size)
            if not rows:
                break

            seen += len(rows)
            unseen = [(r[0], r[1]) for r in rows if r[0] not in exclude_ids]
            if not unseen:
                continue

            c_ids = np.array([r[0] for r in unseen], dtype=np.int64)
            c_blobs = [r[1] for r in unseen]
            X = np.stack([unpack_binary_state(b, num_bits) for b in c_blobs])

            preds = []
            for i in range(0, len(X), batch_size):
                bx = torch.from_numpy(X[i : i + batch_size]).to(device)
                preds.append(model(bx).detach().cpu().numpy())
            c_proj = pca.transform(np.concatenate(preds, axis=0)).astype(np.float32)

            d_q, _ = q_tree.query(c_proj, k=min(k, len(q_proj)))
            d_q = d_q.mean(axis=1) if d_q.ndim > 1 else d_q
            c_scores = np.exp(-0.5 * (d_q / sigma_q) ** 2).astype(np.float32)

            comb_scores = np.concatenate([best_scores, c_scores])
            comb_ids = np.concatenate([best_ids, c_ids])
            comb_blobs = best_blobs + c_blobs
            comb_proj = np.vstack([best_proj, c_proj])

            if len(comb_scores) > pool_size:
                keep = np.argpartition(-comb_scores, pool_size)[:pool_size]
                best_scores = comb_scores[keep]
                best_ids = comb_ids[keep]
                best_blobs = [comb_blobs[i] for i in keep]
                best_proj = comb_proj[keep]
            else:
                best_scores, best_ids, best_blobs, best_proj = comb_scores, comb_ids, comb_blobs, comb_proj

            print(f"  Streamed {seen:,} topologies | Pool size: {len(best_ids):,} | Min affinity: {best_scores.min():.4f}", flush=True)

    engine.dispose()
    return {
        "cand_ids": best_ids,
        "cand_blobs": best_blobs,
        "cand_proj": best_proj,
        "cand_affinity": best_scores,
        "sigma_q": sigma_q,
        "pca": pca,
    }


# =============================================================================
# 5. MAIN GUIDED ORCHESTRATOR
# =============================================================================

def build_tilings_guided_db(
    N: int,
    symmetry: str,
    query_cwks: np.ndarray,
    time_limit: int = 30,
    external_timeout: int = 35,
    diversity_threshold: int = 4,
    num_solutions: int = 10,
    pool_size: int = 100000,
    batch_topos: int = 24,
    k: int = 15,
    lam: float = 0.25,
    max_tilings: int = None,
    max_runtime_sec: int = None,
    storage_dir: str = "database/tilings/storage",
    model_dir: str = "database/models/surrogates",
):
    print(f"\n=== Guided Tiling Pipeline Initializing (N={N}, Symmetry={symmetry}) ===", flush=True)
    os.makedirs(storage_dir, exist_ok=True)

    src_db_path = os.path.join(storage_dir, f"topologies_{N}_{symmetry}.db")
    dest_db_path = os.path.join(storage_dir, f"tilings_{N}_{symmetry}.db")
    stats_filepath = os.path.join(storage_dir, f"stats_{N}_{symmetry}_tilings.json")
    pool_cache_path = os.path.join(storage_dir, f"candidate_pool_{N}_{symmetry}.pkl")
    model_path = os.path.join(model_dir, f"surrogate_{N}_{symmetry}_cwks_best.pt")

    if not os.path.exists(src_db_path):
        raise FileNotFoundError(f"Source topologies DB not found: {src_db_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained surrogate model not found: {model_path}")

    deadline = (time.time() + max_runtime_sec) if max_runtime_sec is not None else None

    # Count total source topologies (read-only) for accurate stats JSON
    src_engine = create_engine(f"sqlite:///file:{src_db_path}?mode=ro&uri=true")
    with src_engine.connect() as conn:
        total_source_topos = int(conn.execute(text("SELECT COUNT(*) FROM states")).scalar() or 0)
    src_engine.dispose()

    # Open or create destination DB (supports resuming from moved experiment DBs)
    dest_engine = create_engine(f"sqlite:///{dest_db_path}")
    DestBase.metadata.create_all(dest_engine)
    dest_session = sessionmaker(bind=dest_engine)()

    # Load already-evaluated topologies from destination DB
    eval_rows = dest_session.query(Topology.id, Topology.binary_state, Topology.status).filter(Topology.status != 0).all()
    evaluated_ids = {r[0] for r in eval_rows}
    evaluated_blobs = {r[1] for r in eval_rows}
    existing_success_blobs = [r[1] for r in eval_rows if r[2] == 1]
    total_saved = dest_session.query(func.count(Tiling.id)).scalar() or 0

    print(
        f"Existing DB status: {total_saved:,} tilings | "
        f"{len(evaluated_ids):,} evaluated topologies ({len(existing_success_blobs):,} succeeded) "
        f"out of {total_source_topos:,} source topologies.",
        flush=True,
    )
    _write_tiling_stats(dest_session, stats_filepath, total_source_topos)

    if max_tilings is not None and total_saved >= max_tilings:
        print(f"Already reached target max_tilings ({total_saved:,} >= {max_tilings:,}). Skipping.", flush=True)
        dest_session.close()
        dest_engine.dispose()
        return

    device = get_device()
    model = _load_surrogate_model(model_path, device)

    # Load or build candidate pool
    pool = None
    if os.path.exists(pool_cache_path):
        print(f"Loading cached candidate pool from {pool_cache_path}...", flush=True)
        with open(pool_cache_path, "rb") as f:
            pool = pickle.load(f)

    def _refresh_pool():
        print(f"Streaming top-{pool_size:,} unseen candidates from {src_db_path}...", flush=True)
        new_pool = stream_unseen_candidates(
            topo_db_path=src_db_path,
            model=model,
            query_cwks=query_cwks,
            N=N,
            device=device,
            exclude_ids=evaluated_ids,
            pool_size=pool_size,
            k=k,
        )
        with open(pool_cache_path, "wb") as f:
            pickle.dump(new_pool, f)
        print(f"Saved candidate pool to {pool_cache_path}", flush=True)
        return new_pool

    if pool is None:
        pool = _refresh_pool()

    # Seed 10D PCA density tracker with ALL existing successful topologies in dest DB
    pca = pool["pca"]
    selected_proj_list = []
    if existing_success_blobs:
        print(f"Projecting {len(existing_success_blobs):,} existing successful topologies into 10D PCA space...", flush=True)
        init_proj = _project_blobs_to_pca(existing_success_blobs, model, pca, N, device)
        selected_proj_list.extend(init_proj)

    batch_num = 0
    stopped_by_deadline = False

    while True:
        cand_ids = pool["cand_ids"]
        cand_blobs = pool["cand_blobs"]
        cand_proj = pool["cand_proj"]
        cand_affinity = pool["cand_affinity"]
        sigma_q = pool["sigma_q"]

        if len(cand_ids) == 0:
            print("No unseen topologies remaining in source database.", flush=True)
            break

        id_to_idx = {int(tid): i for i, tid in enumerate(cand_ids)}
        selected_mask = np.array(
            [(int(tid) in evaluated_ids) or (blob in evaluated_blobs) for tid, blob in zip(cand_ids, cand_blobs)],
            dtype=bool,
        )

        # If cached pool is exhausted, re-stream a fresh pool of unseen topologies
        if np.all(selected_mask):
            if len(evaluated_ids) >= total_source_topos:
                print("All source topologies have been evaluated.", flush=True)
                break
            print("Candidate pool exhausted. Streaming a fresh pool of unseen topologies...", flush=True)
            pool = _refresh_pool()
            if len(pool["cand_ids"]) == 0:
                break
            # Re-project existing successful topologies if PCA basis changed
            if pool["pca"] is not pca and existing_success_blobs:
                pca = pool["pca"]
                selected_proj_list = list(_project_blobs_to_pca(existing_success_blobs, model, pca, N, device))
            continue

        while not np.all(selected_mask):
            if max_tilings is not None and total_saved >= max_tilings:
                break
            if deadline is not None and time.time() >= deadline:
                stopped_by_deadline = True
                break

            batch_num += 1

            # 1. Score remaining candidates in 10D PCA space
            if len(selected_proj_list) == 0:
                scores = cand_affinity.copy()
            else:
                sel_tree = cKDTree(np.vstack(selected_proj_list))
                d_sel, _ = sel_tree.query(cand_proj, k=min(k, len(selected_proj_list)))
                d_sel = d_sel.mean(axis=1) if d_sel.ndim > 1 else d_sel
                db_density = np.exp(-0.5 * (d_sel / sigma_q) ** 2)
                scores = cand_affinity / (db_density + lam)

            scores[selected_mask] = -1.0
            top_indices = np.argsort(-scores)[:batch_topos]

            to_solve = []
            for idx in top_indices:
                if selected_mask[idx]:
                    continue
                selected_mask[idx] = True
                tid = int(cand_ids[idx])
                blob = cand_blobs[idx]
                if tid in evaluated_ids or blob in evaluated_blobs:
                    continue
                to_solve.append((tid, blob))

            if not to_solve:
                continue

            # 2. Solve batch in parallel
            solved_dict, timeouts, fails = _solve_batch_parallel(
                to_solve,
                N=N,
                symmetry=symmetry,
                time_limit=time_limit,
                external_timeout=external_timeout,
                diversity_threshold=diversity_threshold,
                num_solutions=num_solutions,
            )

            # 3. Upsert Topology statuses and insert new unique Tilings
            topo_inserts = []
            tiling_inserts = []
            solved_ok = 0

            for tid, (status, tilings_data) in solved_dict.items():
                idx = id_to_idx[tid]
                blob = cand_blobs[idx]
                evaluated_ids.add(tid)
                evaluated_blobs.add(blob)
                topo_inserts.append({"id": tid, "binary_state": blob, "status": status})

                if status == 1 and tilings_data:
                    solved_ok += 1
                    existing_success_blobs.append(blob)
                    selected_proj_list.append(cand_proj[idx])
                    for t_data in tilings_data:
                        tiling_inserts.append({
                            "topology_id": tid,
                            "hashed_tiling": t_data["tiling_hash"],
                            "tiling_blob": t_data["blob_bytes"],
                            "embedding": t_data["embedding_bytes"],
                        })

            if topo_inserts:
                stmt_top = insert(Topology).values(topo_inserts)
                stmt_top = stmt_top.on_conflict_do_update(
                    index_elements=["id"],
                    set_={"status": stmt_top.excluded.status},
                )
                dest_session.execute(stmt_top)

            if tiling_inserts:
                seen_h = set()
                dedup_tilings = []
                for row in tiling_inserts:
                    if row["hashed_tiling"] not in seen_h:
                        seen_h.add(row["hashed_tiling"])
                        dedup_tilings.append(row)
                stmt_til = insert(Tiling).values(dedup_tilings).on_conflict_do_nothing(
                    index_elements=["hashed_tiling"]
                )
                dest_session.execute(stmt_til)

            dest_session.commit()
            total_saved = dest_session.query(func.count(Tiling.id)).scalar() or 0
            _write_tiling_stats(dest_session, stats_filepath, total_source_topos)

            target_str = f"/{max_tilings:,}" if max_tilings is not None else ""
            print(
                f"[Guided {N}_{symmetry} | Batch {batch_num:04d}] "
                f"Tilings: {total_saved:,}{target_str} | "
                f"Solved: {solved_ok} | Timeouts: {timeouts} | Fails: {fails}",
                flush=True,
            )

        if stopped_by_deadline or (max_tilings is not None and total_saved >= max_tilings):
            break

    final_override = "time_limit_reached" if stopped_by_deadline else None
    _write_tiling_stats(dest_session, stats_filepath, total_source_topos, status_override=final_override)
    print(f"=== Finished {N}_{symmetry} | Total unique tilings: {total_saved:,} ===", flush=True)

    dest_session.close()
    dest_engine.dispose()


if __name__ == "__main__":
    mp.freeze_support()

    QUERY_LOGS_PATH = "database/logs/query_logs.csv"
    all_query_cwks = load_query_cwks(QUERY_LOGS_PATH)

    timelimit = 6 * 3600

    build_queue = [
        {"N": 4, "symmetry": "diag", "max_tilings": 200000, "max_runtime_sec": timelimit},
        # {"N": 4, "symmetry": "book", "max_tilings": 200000, "max_runtime_sec": timelimit},
        # {"N": 3, "symmetry": "none", "max_tilings": 200000, "max_runtime_sec": timelimit},
        # {"N": 4, "symmetry": "none", "max_tilings": 200000, "max_runtime_sec": timelimit},
    ]

    with keep.running():
        for cfg in build_queue:
            build_tilings_guided_db(
                N=cfg["N"],
                symmetry=cfg["symmetry"],
                query_cwks=all_query_cwks,
                time_limit=cfg.get("time_limit", 30),
                external_timeout=cfg.get("external_timeout", 35),
                diversity_threshold=cfg.get("diversity_threshold", 4),
                num_solutions=cfg.get("num_solutions", 10),
                pool_size=cfg.get("pool_size", 100000),
                batch_topos=cfg.get("batch_topos", 24),
                max_tilings=cfg.get("max_tilings", None),
                max_runtime_sec=cfg.get("max_runtime_sec", None),
            )
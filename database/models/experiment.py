import os
import json
import ast
import pickle
import numpy as np
import pandas as pd
import networkx as nx
import torch
from wakepy import keep
import faiss
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import time
import sqlite3
import multiprocessing as mp
# Surrogate model & bitstring helpers
from database.models.train_surrogate import (
    get_device,
    num_internal_edges,
    unpack_binary_state,
    TopologySurrogateMLP,
)

# Production pipeline imports
from sqlalchemy.dialects.sqlite import insert
from database.tilings.build_tilings import (
    DestBase,
    Topology,
    Tiling,
    process_topology_task,
)
from database.tilings.faiss_cache import compute_wks_signature, DIMENSION
from src.engine.tree import extract_eigenvalues, EIG_COUNT, RESOLUTION

# =============================================================================
# CONFIGURATION
# =============================================================================

N = 4
SYMMETRY = "book"
SIZES = [100, 500, 1000, 2000, 5000, 8000, 11000, 14000,17000, 20000, 23000, 26000,30000]
NUM_EVAL_QUERIES = 100
TOP_K = 5
SEED = 42

TRUE_DB_PATH = f"database/tilings/storage/tilings_{N}_{SYMMETRY}.db"
TOPO_DB_PATH = f"database/tilings/storage/topologies_{N}_{SYMMETRY}.db"
FAISS_PREFIX = f"database/tilings/faiss_cache/db_{N}_{SYMMETRY}"
MODEL_PATH = f"database/models/surrogates/surrogate_{N}_{SYMMETRY}_cwks_best.pt"
QUERY_LOGS_PATH = "database/logs/query_logs.csv"

OUT_DIR = "database/models/test_dbs"
RESULTS_CSV = os.path.join(OUT_DIR, f"eval_results_{N}_{SYMMETRY}.csv")
PLOT_PATH = os.path.join(OUT_DIR, f"random_vs_guided_{N}_{SYMMETRY}.pdf")

CANDIDATE_POOL_SIZE = 50000
STREAM_CHUNK_SIZE = 100000


# =============================================================================
# 1. CWKS & ON-THE-FLY SOLVER WRAPPERS
# =============================================================================

def tree_to_cwks(tree) -> np.ndarray:
    """Converts a NetworkX tree into a 64D CWKS float32 vector using the production pipeline."""
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)

def solve_topology_fn(
    binary_state: bytes,
    N: int = N,
    symmetry: str = SYMMETRY,
    time_limit: int = 30,
    diversity_threshold: int = 4,
    num_solutions: int = 10,
) -> list:
    """
    Reuses build_tilings.process_topology_task on an unseen topology binary_state
    and returns a list of 64D CWKS float32 vectors (one per unique valid tiling).
    """
    _, status, tilings_data = process_topology_task(
        topo_id=-1,
        binary_state=binary_state,
        n_val=N,
        symmetry_val=symmetry,
        time_lim=time_limit,
        diversity_threshold=diversity_threshold,
        num_solutions=num_solutions,
    )
    if status != 1 or not tilings_data:
        return []

    cwks_results = []
    seen_hashes = set()
    for t_data in tilings_data:
        h = t_data["tiling_hash"]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        tree = pickle.loads(t_data["embedding_bytes"])
        cwks_results.append(tree_to_cwks(tree))

    return cwks_results

# =============================================================================
# 2. DATA LOADERS (READ-ONLY)
# =============================================================================

def load_full_db_readonly(db_path: str, faiss_prefix: str):
    """
    Loads all valid tilings from tilings_{N}_{sym}.db (read-only).
    Uses the precomputed FAISS cache if present; otherwise computes CWKS from pickled trees.
    Returns:
        tiling_ids: (M,) int64
        topo_ids:   (M,) int64
        cwks:       (M, 64) float32
        existing_blob_to_cwks: dict[bytes -> list[np.ndarray]]
    """
    engine = create_engine(f"sqlite:///file:{db_path}?mode=ro&uri=true")
    Session = sessionmaker(bind=engine)
    session = Session()

    index_path = f"{faiss_prefix}_l2.index"
    data_path = f"{faiss_prefix}_data.pkl"

    # Map tiling_id -> (topology_id, binary_state)
    rows = (
        session.query(Tiling.id, Tiling.topology_id, Topology.binary_state)
        .join(Topology, Tiling.topology_id == Topology.id)
        .all()
    )
    tiling_meta = {t_id: (top_id, blob) for t_id, top_id, blob in rows}

    tiling_ids, topo_ids, cwks_list = [], [], []
    existing_blob_to_cwks = {}

    if os.path.exists(index_path) and os.path.exists(data_path):
        print(f"Loading precomputed CWKS vectors from {index_path}...")
        with open(data_path, "rb") as f:
            faiss_map = pickle.load(f)["faiss_map"]
        index = faiss.read_index(index_path)
        all_vecs = index.reconstruct_n(0, index.ntotal)

        for faiss_idx, t_id in faiss_map.items():
            meta = tiling_meta.get(t_id)
            if meta is None:
                continue
            top_id, blob = meta
            vec = all_vecs[faiss_idx].astype(np.float32)
            tiling_ids.append(t_id)
            topo_ids.append(top_id)
            cwks_list.append(vec)
            existing_blob_to_cwks.setdefault(blob, []).append(vec)
    else:
        print("FAISS cache not found; computing CWKS from pickled trees in SQLite...")
        all_tilings = session.query(Tiling.id, Tiling.embedding).all()
        for t_id, tree_bytes in all_tilings:
            meta = tiling_meta.get(t_id)
            if meta is None:
                continue
            top_id, blob = meta
            vec = tree_to_cwks(pickle.loads(tree_bytes))
            tiling_ids.append(t_id)
            topo_ids.append(top_id)
            cwks_list.append(vec)
            existing_blob_to_cwks.setdefault(blob, []).append(vec)

    session.close()
    engine.dispose()

    return (
        np.array(tiling_ids, dtype=np.int64),
        np.array(topo_ids, dtype=np.int64),
        np.stack(cwks_list).astype(np.float32),
        existing_blob_to_cwks,
    )

def _parse_logged_tree(raw_val) -> nx.Graph:
    """Reconstructs a weighted NetworkX tree from a logged JSON string."""
    if isinstance(raw_val, str):
        try:
            data = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            data = json.loads(raw_val)
    else:
        data = raw_val
    if isinstance(data, dict):
        # Handle standard {nodes, edges/links} JSON from the web frontend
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
                        dx = node_pos[u][0] - node_pos[v][0]
                        dy = node_pos[u][1] - node_pos[v][1]
                        length = float(np.hypot(dx, dy))
                    else:
                        length = 1.0
                else:
                    u, v = e[0], e[1]
                    length = float(e[2]) if len(e) > 2 else 1.0

                if u is not None and v is not None and length > 0:
                    G.add_edge(u, v, length=length)
            return G

    elif isinstance(data, list):
        # Fallback for raw edge list: [[u, v, length], ...]
        G = nx.Graph()
        for e in data:
            G.add_edge(e[0], e[1], length=float(e[2]) if len(e) > 2 else 1.0)
        return G

    raise ValueError("Unrecognized tree JSON format")


def load_query_cwks(csv_path: str) -> np.ndarray:
    """Loads logged trees from 'query tree' in query_logs.csv and embeds them into 64D CWKS."""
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
            continue

    if not vecs:
        raise ValueError("No valid trees could be parsed from 'query tree'.")

    print(f"Embedded {len(vecs):,} logged query trees (skipped {skipped:,} invalid/disconnected).")
    return np.stack(vecs).astype(np.float32)
# =============================================================================
# 3. EVALUATION & SAVING
# =============================================================================

def evaluate_subset(db_cwks: np.ndarray, eval_queries: np.ndarray, top_k: int = 5):
    index = faiss.IndexFlatL2(db_cwks.shape[1])
    index.add(np.ascontiguousarray(db_cwks, dtype=np.float32))

    sq_dists, _ = index.search(np.ascontiguousarray(eval_queries, dtype=np.float32), top_k)
    l2_dists = np.sqrt(np.maximum(sq_dists, 0.0))

    return float(l2_dists.mean()), float(l2_dists.mean(axis=1).std())


def save_test_db(path: str, tiling_ids: np.ndarray, topo_ids: np.ndarray, cwks: np.ndarray):
    np.savez_compressed(path, tiling_ids=tiling_ids, topo_ids=topo_ids, cwks=cwks)


# =============================================================================
# 4. STREAMING CANDIDATES & GUIDED SELECTION (FROM ~13M TOPOLOGIES DB)
# =============================================================================
def _guided_worker(topo_id, binary_state, N, symmetry, time_limit, diversity_threshold, num_solutions, return_dict):
    """Top-level worker returning the full (topo_id, status, tilings_data) tuple."""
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
    batch_items, N, symmetry, time_limit=30, external_timeout=35,
    diversity_threshold=4, num_solutions=10, num_workers=None
):
    """
    Solves a batch of (topo_id, binary_state) pairs in parallel with hard external timeouts.
    Returns dict[topo_id -> (status, tilings_data)] plus timeout/fail counts.
    """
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


def _init_guided_prod_db(db_path: str):
    """Creates/opens guided DB using the exact production Topology/Tiling schema."""
    engine = create_engine(f"sqlite:///{db_path}")
    DestBase.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    return engine, Session()

@torch.no_grad()
def stream_top_candidates_from_topo_db(
    topo_db_path: str,
    model_path: str,
    ref_queries: np.ndarray,
    N: int,
    pool_size: int = 50000,
    chunk_size: int = 100000,
    batch_size: int = 8192,
    k: int = 15,
):
    device = get_device()
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = TopologySurrogateMLP(input_dim=ckpt["input_dim"], output_dim=ckpt["output_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    num_bits = num_internal_edges(N)

    pca = PCA(n_components=min(10, ref_queries.shape[1]))
    q_proj = pca.fit_transform(ref_queries)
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

            c_ids = np.array([r[0] for r in rows], dtype=np.int64)
            c_blobs = [r[1] for r in rows]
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

            seen += len(rows)
            print(f"  Streamed {seen:,} topologies | Pool min affinity: {best_scores.min():.4f}")

    engine.dispose()
    return best_ids, best_blobs, best_proj, best_scores, sigma_q
def build_guided_tilings_from_pool(
    cand_ids: np.ndarray,
    cand_blobs: list,
    cand_proj: np.ndarray,
    cand_affinity: np.ndarray,
    sigma_q: float,
    true_db_path: str,
    guided_db_path: str,
    max_size: int,
    k: int = 15,
    lam: float = 0.25,
    batch_topos: int = 24,
):
    """
    Iteratively selects topologies in batches, copies cache hits from `true_db_path`
    or solves unseen ones in parallel, and writes directly to a production-schema SQLite DB.
    """
    dest_engine, dest_session = _init_guided_prod_db(guided_db_path)

    # Read-only connection to true DB for copying already-solved Topology/Tiling rows
    ro_engine = create_engine(f"sqlite:///file:{true_db_path}?mode=ro&uri=true")
    ro_session = sessionmaker(bind=ro_engine)()
    existing_blob_to_ro_tid = dict(
        ro_session.query(Topology.binary_state, Topology.id).filter(Topology.status == 1).all()
    )

    # Resume support
    total_saved = dest_session.query(Tiling).count()
    already_done_ids = {r[0] for r in dest_session.query(Topology.id).all()}

    id_to_idx = {int(tid): i for i, tid in enumerate(cand_ids)}
    selected_mask = np.zeros(len(cand_ids), dtype=bool)
    selected_proj_list = []

    for tid in already_done_ids:
        if tid in id_to_idx:
            idx = id_to_idx[tid]
            selected_mask[idx] = True
            selected_proj_list.append(cand_proj[idx])

    if total_saved > 0:
        print(f"Resuming from {guided_db_path}: {total_saved:,} tilings ({len(already_done_ids):,} topologies) already on disk.", flush=True)

    t0 = time.time()
    batch_num = 0

    while total_saved < max_size and not np.all(selected_mask):
        batch_num += 1
        bt0 = time.time()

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

        # 2. Split batch into cache hits vs. unseen topologies
        to_solve = []
        topo_inserts = []
        tiling_inserts = []
        cache_hits = 0

        for idx in top_indices:
            if selected_mask[idx]:
                continue
            selected_mask[idx] = True
            tid = int(cand_ids[idx])
            blob = cand_blobs[idx]

            ro_tid = existing_blob_to_ro_tid.get(blob)
            if ro_tid is not None:
                cache_hits += 1
                selected_proj_list.append(cand_proj[idx])
                topo_inserts.append({"id": tid, "binary_state": blob, "status": 1})
                ro_tilings = ro_session.query(Tiling).filter(Tiling.topology_id == ro_tid).all()
                for t in ro_tilings:
                    tiling_inserts.append({
                        "topology_id": tid,
                        "hashed_tiling": t.hashed_tiling,
                        "tiling_blob": t.tiling_blob,
                        "embedding": t.embedding,
                    })
            else:
                to_solve.append((tid, blob))

        # 3. Solve unseen topologies in parallel
        solved_dict, timeouts, fails = _solve_batch_parallel(
            to_solve, N=N, symmetry=SYMMETRY, time_limit=30, external_timeout=35
        )
        solved_ok = 0
        for tid, (status, tilings_data) in solved_dict.items():
            idx = id_to_idx[tid]
            topo_inserts.append({"id": tid, "binary_state": cand_blobs[idx], "status": status})
            if status == 1 and tilings_data:
                solved_ok += 1
                selected_proj_list.append(cand_proj[idx])
                for t_data in tilings_data:
                    tiling_inserts.append({
                        "topology_id": tid,
                        "hashed_tiling": t_data["tiling_hash"],
                        "tiling_blob": t_data["blob_bytes"],
                        "embedding": t_data["embedding_bytes"],
                    })

        # 4. Flush batch to production-schema SQLite DB
        if topo_inserts:
            stmt_top = insert(Topology).values(topo_inserts).on_conflict_do_nothing(index_elements=["id"])
            dest_session.execute(stmt_top)

        if tiling_inserts:
            # Deduplicate hashes within batch
            seen_h = set()
            dedup_tilings = []
            for row in tiling_inserts:
                if row["hashed_tiling"] not in seen_h:
                    seen_h.add(row["hashed_tiling"])
                    dedup_tilings.append(row)
            stmt_til = insert(Tiling).values(dedup_tilings).on_conflict_do_nothing(index_elements=["hashed_tiling"])
            dest_session.execute(stmt_til)

        dest_session.commit()
        total_saved = dest_session.query(Tiling).count()

        elapsed = time.time() - t0
        rate = total_saved / elapsed if elapsed > 0 else 0.0
        print(
            f"[Guided Batch {batch_num:03d}] Tilings: {total_saved:,}/{max_size:,} | "
            f"Cache hits: {cache_hits} | Solved: {solved_ok} | "
            f"Timeouts: {timeouts} | Fails: {fails} | "
            f"Batch: {time.time() - bt0:.1f}s | Rate: {rate:.1f} tilings/s",
            flush=True,
        )

    # Read back ordered pickled trees from SQLite and compute CWKS for evaluation
    print(f"Computing CWKS for {min(total_saved, max_size):,} guided tilings from {guided_db_path}...", flush=True)
    emb_rows = (
        dest_session.query(Tiling.embedding)
        .order_by(Tiling.id.asc())
        .limit(max_size)
        .all()
    )
    guided_cwks = np.stack([tree_to_cwks(pickle.loads(r[0])) for r in emb_rows]).astype(np.float32)

    ro_session.close()
    ro_engine.dispose()
    dest_session.close()
    dest_engine.dispose()
    return guided_cwks
# =============================================================================
# 5. MAIN EXPERIMENT & PLOTTING
# =============================================================================

def run_experiment():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"Loading true DB (read-only): {TRUE_DB_PATH}")
    tiling_ids, topo_ids, all_cwks, existing_blob_to_cwks = load_full_db_readonly(
        TRUE_DB_PATH, FAISS_PREFIX
    )
    print(f"Loaded {len(tiling_ids):,} tilings across {len(existing_blob_to_cwks):,} unique topologies.")

    print(f"Loading query logs: {QUERY_LOGS_PATH}")
    all_queries = load_query_cwks(QUERY_LOGS_PATH)
    perm = rng.permutation(len(all_queries))
    eval_queries = all_queries[perm[:NUM_EVAL_QUERIES]]
    ref_queries = all_queries[perm[NUM_EVAL_QUERIES:]]
    print(f"Split queries -> Eval: {len(eval_queries)} | Guided Reference: {len(ref_queries)}")

    results = []

    # --- PHASE A: RANDOM DATABASES ---
    print("\n=== Phase A: Building & Evaluating RANDOM Databases ===")
    for size in SIZES:
        if size > len(tiling_ids):
            print(f"Skipping size {size} (exceeds DB size {len(tiling_ids)}).")
            continue

        idx = rng.choice(len(tiling_ids), size=size, replace=False)
        sub_cwks = all_cwks[idx]

        db_out = os.path.join(OUT_DIR, f"random_{N}_{SYMMETRY}_{size}.npz")
        save_test_db(db_out, tiling_ids[idx], topo_ids[idx], sub_cwks)

        mean_d, std_d = evaluate_subset(sub_cwks, eval_queries, top_k=TOP_K)
        results.append({
            "method": "random",
            "N": N,
            "symmetry": SYMMETRY,
            "db_size": size,
            "mean_top5_l2": mean_d,
            "std_query_l2": std_d,
        })
        print(f"[Random] Size {size:6d} | Mean Top-5 L2: {mean_d:.5f} (± {std_d:.5f})")

    pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
    print(f"Saved intermediate Random results to {RESULTS_CSV}")

    # --- PHASE B: GUIDED DATABASES (SSD-BACKED & MULTIPROCESSED) ---
    print(f"\n=== Phase B: Guided Expansion from {TOPO_DB_PATH} ===", flush=True)
    pool_cache_path = os.path.join(OUT_DIR, f"candidate_pool_{N}_{SYMMETRY}.pkl")
    guided_db_path = os.path.join(OUT_DIR, f"guided_{N}_{SYMMETRY}.db")

    if os.path.exists(pool_cache_path):
        print(f"Loading cached top-{CANDIDATE_POOL_SIZE:,} candidate pool from {pool_cache_path}...", flush=True)
        with open(pool_cache_path, "rb") as f:
            cand_ids, cand_blobs, cand_proj, cand_affinity, sigma_q = pickle.load(f)
    else:
        cand_ids, cand_blobs, cand_proj, cand_affinity, sigma_q = stream_top_candidates_from_topo_db(
            topo_db_path=TOPO_DB_PATH,
            model_path=MODEL_PATH,
            ref_queries=ref_queries,
            N=N,
            pool_size=CANDIDATE_POOL_SIZE,
            chunk_size=STREAM_CHUNK_SIZE,
        )
        with open(pool_cache_path, "wb") as f:
            pickle.dump((cand_ids, cand_blobs, cand_proj, cand_affinity, sigma_q), f)
        print(f"Saved candidate pool to {pool_cache_path}", flush=True)
    guided_cwks = build_guided_tilings_from_pool(
        cand_ids=cand_ids,
        cand_blobs=cand_blobs,
        cand_proj=cand_proj,
        cand_affinity=cand_affinity,
        sigma_q=sigma_q,
        true_db_path=TRUE_DB_PATH,
        guided_db_path=guided_db_path,
        max_size=max(SIZES),
    )

    for size in SIZES:
        if size > len(guided_cwks):
            continue
        mean_d, std_d = evaluate_subset(guided_cwks[:size], eval_queries, top_k=TOP_K)
        results.append({
            "method": "guided",
            "N": N,
            "symmetry": SYMMETRY,
            "db_size": size,
            "mean_top5_l2": mean_d,
            "std_query_l2": std_d,
        })
        print(f"[Guided] Size {size:6d} | Mean Top-5 L2: {mean_d:.5f} (± {std_d:.5f})", flush=True)

    # --- PHASE C: PLOT COMPARISON ---

    df_res = pd.DataFrame(results)
    df_res.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved all results to {RESULTS_CSV}")
    results = pd.read_csv(RESULTS_CSV)
    df_res = results[(results["N"] == N) & (results["symmetry"] == SYMMETRY)]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method, label, color, marker in [
        ("random", "Random Expansion", "#6c757d", "o"),
        ("guided", "Surrogate-Guided Expansion", "#1f77b4", "s"),
    ]:
        sub = df_res[df_res["method"] == method].sort_values("db_size")
        ax.plot(
            sub["db_size"],
            sub["mean_top5_l2"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.2,
            markersize=6,
        )

    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Database Size (Number of Tilings)", fontsize=11)
    ax.set_ylabel(f"Mean Top-{TOP_K} CWKS $L_2$ Distance\n({NUM_EVAL_QUERIES} Held-Out Queries)", fontsize=11)
    ax.set_title(f"Random vs. Surrogate-Guided Database Expansion ($N={N}$, {SYMMETRY})", fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    print(f"Saved comparison plot to {PLOT_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    with keep.running():
        run_experiment()
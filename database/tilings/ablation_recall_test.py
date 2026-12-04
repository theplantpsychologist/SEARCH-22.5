import os
import sqlite3
import pickle
import copy
import time
import csv
from collections import defaultdict

import numpy as np
import networkx as nx
import faiss
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# --- Core Engine & DB Imports ---
from database.tilings.build_tilings import Tiling
from src.engine.tree import (
    extract_eigenvalues,
    resample_tree,
    merge_edges,
    EIG_COUNT,
    RESOLUTION,
)
from database.tilings.faiss_cache_hkt import get_t_scales
from database.tilings.faiss_cache import DIMENSION, E_SWEEP, TWO_VARIANCE


# =============================================================================
# 1. SPECTRAL EMBEDDING FUNCTIONS
# =============================================================================

def compute_hks_base(eigenvalues, dim=DIMENSION):
    """Heat Kernel Trace / Signature (normalized to start near 1.0)."""
    t_scales = get_t_scales(dim)
    is_1d = eigenvalues.ndim == 1
    if is_1d:
        eigenvalues = eigenvalues.reshape(1, -1)

    n_samples = eigenvalues.shape[0]
    signatures = np.zeros((n_samples, dim), dtype=np.float32)
    for j, t in enumerate(t_scales):
        signatures[:, j] = np.sum(np.exp(-t * eigenvalues), axis=1)

    norms = signatures[:, 0:1]
    norms[norms == 0] = 1.0
    signatures = signatures / norms
    return signatures[0] if is_1d else signatures


def compute_wks_base(eigenvalues, dim=DIMENSION):
    """Wave Kernel Signature (raw PDF)."""
    is_1d = eigenvalues.ndim == 1
    if is_1d:
        eigenvalues = eigenvalues.reshape(1, -1)

    n_samples = eigenvalues.shape[0]
    signatures = np.zeros((n_samples, dim), dtype=np.float32)

    valid_mask = eigenvalues > 1e-6
    safe_eigs = np.where(valid_mask, eigenvalues, 1.0)
    log_eigs = np.log(safe_eigs)

    for j, e in enumerate(E_SWEEP):
        band_pass = np.exp(-((e - log_eigs) ** 2) / TWO_VARIANCE)
        band_pass = np.where(valid_mask, band_pass, 0.0)
        signatures[:, j] = np.sum(band_pass, axis=1)

    return signatures[0] if is_1d else signatures


def compute_cwks_base(eigenvalues, dim=DIMENSION):
    """Cumulative Wave Kernel Signature (mass-normalized CDF)."""
    signatures = compute_wks_base(eigenvalues, dim)
    is_1d = signatures.ndim == 1
    if is_1d:
        signatures = signatures.reshape(1, -1)

    cumulative = np.cumsum(signatures, axis=1)
    row_max = cumulative[:, -1:]
    row_max[row_max == 0] = 1.0
    cdf = cumulative / row_max
    return cdf[0] if is_1d else cdf

def compute_geodesic_cdf(orig_tree, dim=DIMENSION, resolution=RESOLUTION):
    """
    64-bin discretized CDF of the mass-weighted pairwise geodesic distance
    distribution on [0, 1]. L1 distance between two CDFs equals discretized W1.
    """
    G = resample_tree(orig_tree, max_norm_length=resolution)
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}

    total_len = sum(d.get("length", 1.0) for _, _, d in G.edges(data=True))
    if total_len <= 0:
        total_len = 1.0

    p = np.zeros(n, dtype=np.float64)
    for u, v, d in G.edges(data=True):
        l_norm = d.get("length", 1.0) / total_len
        d["norm_length"] = l_norm
        p[idx[u]] += 0.5 * l_norm
        p[idx[v]] += 0.5 * l_norm

    p_sum = p.sum()
    p = (p / p_sum) if p_sum > 0 else (np.ones(n, dtype=np.float64) / max(n, 1))

    D = np.zeros((n, n), dtype=np.float64)
    for u, dist_dict in nx.all_pairs_dijkstra_path_length(G, weight="norm_length"):
        i = idx[u]
        for v, dist_val in dist_dict.items():
            D[i, idx[v]] = dist_val

    hist, _ = np.histogram(
        D.ravel(),
        bins=dim,
        range=(0.0, 1.0),
        weights=np.outer(p, p).ravel(),
    )
    cdf = np.cumsum(hist).astype(np.float32)
    if cdf[-1] > 0:
        cdf /= cdf[-1]
    return cdf
# =============================================================================
# 2. FAST ISOMORPHIC TREE INDEX (AHU CANONICALIZATION + EDGE-LENGTH RANKING)
# =============================================================================

def canonicalize_tree_ahu(tree):
    """
    Returns (topo_key, edge_vec) for a tree:
      - topo_key: canonical AHU string uniquely identifying the unrooted tree topology.
      - edge_vec: 1D float32 numpy array of normalized edge lengths in canonical order.
    Collapses degree-2 nodes first so subdivisions without stubs remain isomorphic.
    """
    T = copy.deepcopy(tree)
    merge_edges(T)

    if T.number_of_nodes() == 0:
        return "()", np.array([], dtype=np.float32)
    if T.number_of_nodes() == 1:
        return "(0)", np.array([], dtype=np.float32)

    total_len = sum(data.get("length", 1.0) for _, _, data in T.edges(data=True))
    if total_len <= 0:
        total_len = 1.0

    def _dfs(u, parent):
        children_res = []
        for v in T.neighbors(u):
            if v == parent:
                continue
            c_str, c_lens = _dfs(v, u)
            e_len = T[u][v].get("length", 1.0) / total_len
            children_res.append((c_str, e_len, c_lens))

        # Sort by topological string first, breaking ties by edge length
        children_res.sort(key=lambda x: (x[0], x[1]))

        topo_str = "(" + "".join(c[0] for c in children_res) + ")"
        lens = []
        for _, e_len, c_lens in children_res:
            lens.append(e_len)
            lens.extend(c_lens)
        return topo_str, lens

    # Unrooted tree has 1 or 2 centers; pick the lexicographically smallest rooting
    centers = nx.center(T)
    best_str = None
    best_lens = None
    for c in centers:
        s, l = _dfs(c, None)
        if best_str is None or (s, l) < (best_str, best_lens):
            best_str = s
            best_lens = l

    return best_str, np.array(best_lens, dtype=np.float32)


class FastIsomorphicIndex:
    """O(1) topology bucket lookup + vectorized L2 edge-length ranking."""
    def __init__(self):
        self.buckets = defaultdict(list)  # topo_key -> [(tiling_id, edge_vec), ...]
        self.compiled = {}                # topo_key -> (ids_array, mat_2d)

    def add(self, tiling_id, tree):
        topo_key, edge_vec = canonicalize_tree_ahu(tree)
        self.buckets[topo_key].append((tiling_id, edge_vec))

    def finalize(self):
        for topo_key, items in self.buckets.items():
            ids = [item[0] for item in items]
            mat = np.vstack([item[1] for item in items]) if len(items[0][1]) > 0 else np.zeros((len(items), 1), dtype=np.float32)
            self.compiled[topo_key] = (ids, mat)
        self.buckets.clear()

    def search(self, query_tree, k=5):
        topo_key, q_vec = canonicalize_tree_ahu(query_tree)
        entry = self.compiled.get(topo_key)
        if entry is None:
            return []

        ids, mat = entry
        if len(q_vec) == 0:
            return ids[:k]

        dists = np.sum((mat - q_vec) ** 2, axis=1)
        top_idx = np.argsort(dists)[:k]
        return [ids[i] for i in top_idx]


# =============================================================================
# 3. IN-MEMORY INDEX BUILDER (ALL 4 METHODS)
# =============================================================================

def build_all_indexes(N, symmetry, use_zscore=False):
    print(f"\n--- Loading Database N={N}, Sym={symmetry} ---")
    db_uri = f"sqlite:///database/tilings/storage/tilings_{N}_{symmetry}.db"
    engine = create_engine(db_uri)
    Session = sessionmaker(bind=engine)
    session = Session()

    all_tilings = session.query(Tiling.id, Tiling.embedding).all()
    session.close()
    engine.dispose()

    if not all_tilings:
        raise ValueError(f"Database {db_uri} is empty or not found.")

    raw_eigs = []
    geo_cdfs = []
    faiss_map = {}
    iso_index = FastIsomorphicIndex()

    print(f"Indexing {len(all_tilings)} trees (spectral + AHU isomorphic)...")
    for idx, (t_id, tree_bytes) in enumerate(all_tilings):
        tree = pickle.loads(tree_bytes)
        eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
        raw_eigs.append(eigs)
        geo_cdfs.append(compute_geodesic_cdf(tree, dim=DIMENSION, resolution=RESOLUTION))
        faiss_map[idx] = t_id
        iso_index.add(t_id, tree)

    iso_index.finalize()
    raw_eigs_np = np.array(raw_eigs, dtype=np.float32)
    geo_cdfs_np = np.array(geo_cdfs, dtype=np.float32)

    spectral_fns = {
        "HKS": compute_hks_base,
        "WKS": compute_wks_base,
        "CWKS": compute_cwks_base,
    }

    spectral_caches = {}
    for name, fn in spectral_fns.items():
        mat = fn(raw_eigs_np, dim=DIMENSION)
        dim = mat.shape[1]
        if use_zscore:
            mu = np.mean(mat, axis=0)
            sigma = np.std(mat, axis=0)
            sigma[sigma < 1e-5] = 1e-5
            z_mat = ((mat - mu) / sigma).astype(np.float32)
        else:
            mu = np.zeros(dim, dtype=np.float32)
            sigma = np.ones(dim, dtype=np.float32)
            z_mat = mat.astype(np.float32)

        index = faiss.IndexFlatL2(dim)
        index.add(z_mat)
        spectral_caches[name] = {
            "index": index,
            "mu": mu,
            "sigma": sigma,
            "dim": dim,
            "base_fn": fn,
        }
        print(f"  -> Built FAISS index for {name}")
    geo_index = faiss.IndexFlat(DIMENSION, faiss.METRIC_L1)
    geo_index.add(geo_cdfs_np)
    spectral_caches["GeodesicCDF"] = {
        "index": geo_index,
        "dim": DIMENSION,
        "is_geodesic": True,
    }
    print("  -> Built FAISS L1 index for GeodesicCDF")

    print(f"  -> Built FastIsomorphicIndex ({len(iso_index.compiled)} unique topologies)")
    return spectral_caches, iso_index, faiss_map


# =============================================================================
# 4. NOISE PERTURBATION FUNCTIONS
# =============================================================================

def perturb_geometric(tree, epsilon):
    """Distorts each edge length by a uniform factor in [1 - epsilon, 1 + epsilon]."""
    new_tree = copy.deepcopy(tree)
    if epsilon == 0.0:
        return new_tree

    for u, v, data in new_tree.edges(data=True):
        scale = np.random.uniform(1.0 - epsilon, 1.0 + epsilon)
        new_length = data.get("length", 1.0) * scale
        data["length"] = new_length
        data["weight"] = 1.0 / max(new_length, 1e-8)
    return new_tree


def perturb_topological(tree, p, stub_epsilon=0.01, resolution=RESOLUTION):
    """
    Subdivides the tree first, then attaches a stub of relative length `stub_epsilon`
    (scaled by total tree length) to a random fraction `p` of nodes.
    """
    subdivided = resample_tree(tree, max_norm_length=resolution)
    if p <= 0.0:
        return subdivided

    total_length = sum(data.get("length", 1.0) for _, _, data in subdivided.edges(data=True))
    if total_length <= 0:
        total_length = 1.0
    stub_length = total_length * stub_epsilon

    nodes = list(subdivided.nodes())
    num_stubs = int(round(p * len(nodes)))
    if num_stubs == 0:
        return subdivided

    chosen_nodes = np.random.choice(nodes, size=num_stubs, replace=False)
    next_node_id = max(nodes) + 1 if nodes else 0

    for u in chosen_nodes:
        subdivided.add_edge(u, next_node_id, length=stub_length, weight=1.0 / max(stub_length, 1e-8))
        next_node_id += 1

    return subdivided


# =============================================================================
# 5. ABLATION RUNNER (SAVES CSVs)
# =============================================================================
def _evaluate_query_batch(ground_truth_trees, perturb_fn, spectral_caches, iso_index, faiss_map, k=5):
    methods = ["Isomorphic", "GeodesicCDF", "HKS", "WKS", "CWKS"]
    hits = {m: 0 for m in methods}

    for true_id, orig_tree in ground_truth_trees:
        noisy_tree = perturb_fn(orig_tree)

        # 1. Isomorphic matching
        iso_ids = iso_index.search(noisy_tree, k=k)
        if true_id in iso_ids:
            hits["Isomorphic"] += 1

        # 2. Spectral + Geodesic CDF methods
        eigs = extract_eigenvalues(noisy_tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
        for name, cache in spectral_caches.items():
            if cache.get("is_geodesic"):
                q_vec = compute_geodesic_cdf(noisy_tree, dim=cache["dim"], resolution=RESOLUTION).reshape(1, -1)
            else:
                sig = cache["base_fn"](eigs, dim=cache["dim"])
                q_vec = ((sig - cache["mu"]) / cache["sigma"]).astype(np.float32).reshape(1, -1)

            _, indices = cache["index"].search(q_vec, k)
            retrieved_ids = [faiss_map.get(idx) for idx in indices[0]]
            if true_id in retrieved_ids:
                hits[name] += 1

    n = len(ground_truth_trees)
    return {m: round((hits[m] / n) * 100.0, 2) for m in methods}
def run_noise_ablations(
    N=4,
    symmetry="diag",
    n_samples=200,
    k_recall=5,
    stub_epsilon=0.01,
    use_zscore=False,
    seed=42,
):
    np.random.seed(seed)
    spectral_caches, iso_index, faiss_map = build_all_indexes(N, symmetry, use_zscore=use_zscore)

    # Fetch random ground-truth trees
    db_path = f"database/tilings/storage/tilings_{N}_{symmetry}.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT id, embedding FROM tilings ORDER BY RANDOM() LIMIT {n_samples}")
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        cursor.execute(f"SELECT id, embedding FROM tiling ORDER BY RANDOM() LIMIT {n_samples}")
        rows = cursor.fetchall()
    finally:
        conn.close()

    ground_truth_trees = [(row[0], pickle.loads(row[1])) for row in rows]
    print(f"Sampled {len(ground_truth_trees)} ground-truth trees.")

    # --- TEST 1: GEOMETRIC NOISE SWEEP ---
    epsilons = np.linspace(0.0, 0.4, 101)  # Step 0.02
    geo_rows = []
    t0 = time.time()
    print(f"\n--- Running Geometric Noise Sweep (Recall@{k_recall}) ---")
    for eps in epsilons:
        recalls = _evaluate_query_batch(
            ground_truth_trees,
            lambda t, e=eps: perturb_geometric(t, e),
            spectral_caches,
            iso_index,
            faiss_map,
            k=k_recall,
        )
        print(f"  eps={eps:.2f} | " + " | ".join(f"{m}: {v:5.1f}%" for m, v in recalls.items()))
        for m, r in recalls.items():
            geo_rows.append({"epsilon": round(float(eps), 4), "method": m, f"recall_at_{k_recall}": r})

    geo_csv = f"ablation_geometric_N{N}_{symmetry}.csv"
    with open(geo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epsilon", "method", f"recall_at_{k_recall}"])
        writer.writeheader()
        writer.writerows(geo_rows)
    print(f"Saved geometric noise results to {geo_csv} ({time.time() - t0:.1f}s)")

    # --- TEST 2: TOPOLOGICAL NOISE SWEEP ---
    p_values = np.linspace(0.0, 0.2, 101)  # Step 0.05
    topo_rows = []
    t1 = time.time()
    print(f"\n--- Running Topological Noise Sweep (stub_eps={stub_epsilon}, Recall@{k_recall}) ---")
    for p in p_values:
        recalls = _evaluate_query_batch(
            ground_truth_trees,
            lambda t, prob=p: perturb_topological(t, prob, stub_epsilon=stub_epsilon),
            spectral_caches,
            iso_index,
            faiss_map,
            k=k_recall,
        )
        print(f"  p={p:.2f} | " + " | ".join(f"{m}: {v:5.1f}%" for m, v in recalls.items()))
        for m, r in recalls.items():
            topo_rows.append({
                "p": round(float(p), 4),
                "stub_epsilon": stub_epsilon,
                "method": m,
                f"recall_at_{k_recall}": r,
            })

    topo_csv = f"ablation_topological_N{N}_{symmetry}.csv"
    with open(topo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["p", "stub_epsilon", "method", f"recall_at_{k_recall}"])
        writer.writeheader()
        writer.writerows(topo_rows)
    print(f"Saved topological noise results to {topo_csv} ({time.time() - t1:.1f}s)")

    return geo_csv, topo_csv


# =============================================================================
# 6. SEPARATE PLOTTING FUNCTION (IMPORTS CSVs -> SAVES PDF)
# =============================================================================
def plot_noise_ablations_from_csv(
    geo_csv,
    topo_csv,
    output_pdf="ablation_noise_comparison.pdf",
    k_recall=5,
):
    df_geo = pd.read_csv(geo_csv)
    df_topo = pd.read_csv(topo_csv)
    recall_col = f"recall_at_{k_recall}"

    styles = {
        "Isomorphic":  {"color": "#e63946", "linestyle": "--", "linewidth": 2.0, "label": "Isomorphic"},
        "GeodesicCDF": {"color": "#f4a261", "linestyle": "--", "linewidth": 2.0, "label": r"Geodesic CDF ($W_1$)"},
        "HKS":         {"color": "#83b50f", "linestyle": "-",  "linewidth": 2.0, "label": "HKS"},
        "WKS":         {"color": "#0aa0a8", "linestyle": "-",  "linewidth": 2.0, "label": "WKS"},
        "CWKS":        {"color": "#1d3557", "linestyle": "-",   "linewidth": 2.5, "label": "CWKS"},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    # Panel 1: Geometric Noise
    for method, st in styles.items():
        sub = df_geo[df_geo["method"] == method].sort_values("epsilon")
        if not sub.empty:
            ax1.plot(sub["epsilon"], sub[recall_col], markersize=4, **st)

    ax1.set_title("(a) Geometric Noise (Edge Distortion)", fontsize=20, pad=14)
    ax1.set_xlabel(r"Edge Distortion Amplitude ($\epsilon$)", fontsize=16)
    ax1.set_ylabel(f"Top-{k_recall} Recall (%)", fontsize=16)
    ax1.set_ylim(-3, 105)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Topological Noise
    stub_eps = df_topo["stub_epsilon"].iloc[0] if "stub_epsilon" in df_topo.columns else 0.01
    for method, st in styles.items():
        sub = df_topo[df_topo["method"] == method].sort_values("p")
        if not sub.empty:
            ax2.plot(sub["p"], sub[recall_col], markersize=4, **st)

    ax2.set_title(rf"(b) Topological Noise (Stubs $\epsilon={stub_eps}$)", fontsize=20, pad=10)
    ax2.set_xlabel(r"Fraction of Subdivided Nodes with Stub ($p$)", fontsize=16)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Shared Legend
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(0.5, 0.0),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {output_pdf}")

if __name__ == "__main__":
    N_VAL = 4
    SYM = "diag"

    # geo_csv, topo_csv = run_noise_ablations(
    #     N=N_VAL,
    #     symmetry=SYM,
    #     n_samples=200,
    #     k_recall=5,
    #     stub_epsilon=0.01,
    #     use_zscore=False,
    # )
    geo_csv = os.path.basename("ablation_geometric_N4_diag.csv")
    topo_csv = os.path.basename("ablation_topological_N4_diag.csv")

    # Step 2: Independently load CSVs and render PDF
    plot_noise_ablations_from_csv(
        geo_csv=geo_csv,
        topo_csv=topo_csv,
        output_pdf=f"ablation_noise_N{N_VAL}_{SYM}.pdf",
        k_recall=5,
    )
import os
import pickle
import sqlite3
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from database.tilings.faiss_cache import compute_wks_signature, DIMENSION
from src.engine.tree import extract_eigenvalues, EIG_COUNT, RESOLUTION

# =============================================================================
# CONFIGURATION
# =============================================================================

DB_CONFIGS = [
    (3, "none"),
    (4, "book"),
    (4, "diag"),
]
SAMPLES_PER_DB = 200  # Total trees = len(DB_CONFIGS) * SAMPLES_PER_DB
SEED = 42

EPS_GRID = np.linspace(0.0, 0.40, 17)   # Geometric noise: [1-eps, 1+eps]
P_GRID = np.linspace(0.0, 0.20, 17)     # Topological noise: fraction p of subdivided nodes
STUB_REL_LEN = 0.01                     # Stub length relative to total tree length

OUT_DIR = "database/models/test_dbs"
PLOT_PATH = os.path.join(OUT_DIR, "cwks_perturbation_calibration.pdf")


# =============================================================================
# 1. CWKS & FAISS-IDENTICAL DISTANCE
# =============================================================================

def tree_to_cwks(tree: nx.Graph) -> np.ndarray:
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)


def faiss_l2_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Exact distance returned by faiss.IndexFlatL2 (squared L2)."""
    diff = v1 - v2
    return float(np.dot(diff, diff))


# =============================================================================
# 2. PERTURBATION FUNCTIONS
# =============================================================================

def perturb_geometric(G: nx.Graph, eps: float, rng: np.random.Generator) -> nx.Graph:
    G_p = G.copy()
    if eps <= 0.0:
        return G_p
    for _, _, data in G_p.edges(data=True):
        scale = rng.uniform(1.0 - eps, 1.0 + eps)
        data["length"] = max(1e-6, float(data.get("length", 1.0)) * scale)
    return G_p


def perturb_topological(
    G: nx.Graph,
    p: float,
    rng: np.random.Generator,
    stub_rel_len: float = STUB_REL_LEN,
    max_seg_rel: float = RESOLUTION,
) -> nx.Graph:
    """Subdivides edges to `RESOLUTION` and attaches stubs of length `stub_rel_len` to fraction `p` of nodes."""
    if p <= 0.0:
        return G.copy()

    total_len = sum(float(d.get("length", 1.0)) for _, _, d in G.edges(data=True))
    if total_len <= 0.0:
        return G.copy()

    G_sub = nx.Graph()
    node_map = {}
    next_id = 0
    for n in G.nodes():
        node_map[n] = next_id
        G_sub.add_node(next_id)
        next_id += 1

    max_seg = max_seg_rel * total_len
    for u, v, d in G.edges(data=True):
        length = float(d.get("length", 1.0))
        n_segs = max(1, int(np.ceil(length / max_seg)))
        seg_len = length / n_segs
        prev = node_map[u]
        for _ in range(1, n_segs):
            cur = next_id
            next_id += 1
            G_sub.add_edge(prev, cur, length=seg_len)
            prev = cur
        G_sub.add_edge(prev, node_map[v], length=seg_len)

    nodes = list(G_sub.nodes())
    n_stubs = int(round(p * len(nodes)))
    if n_stubs > 0:
        chosen = rng.choice(nodes, size=min(n_stubs, len(nodes)), replace=False)
        stub_len = stub_rel_len * total_len
        for host in chosen:
            G_sub.add_edge(int(host), next_id, length=stub_len)
            next_id += 1

    return G_sub


# =============================================================================
# 3. TREE SAMPLING (READ-ONLY)
# =============================================================================

def sample_trees(db_configs, samples_per_db: int) -> list:
    trees = []
    for N, sym in db_configs:
        db_path = f"database/tilings/storage/tilings_{N}_{sym}.db"
        if not os.path.exists(db_path):
            print(f"Skipping missing DB: {db_path}")
            continue
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute(
            f"SELECT embedding FROM tilings ORDER BY RANDOM() LIMIT {int(samples_per_db)}"
        ).fetchall()
        conn.close()
        for (blob,) in rows:
            trees.append(pickle.loads(blob))
        print(f"Sampled {len(rows)} trees from {N}_{sym}")
    return trees


# =============================================================================
# 4. SWEEP & PLOT
# =============================================================================

def run_calibration():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    trees = sample_trees(DB_CONFIGS, SAMPLES_PER_DB)
    if not trees:
        raise RuntimeError("No trees loaded. Check DB_CONFIGS paths.")

    print(f"\nComputing baseline CWKS for {len(trees)} trees...")
    base_cwks = [tree_to_cwks(t) for t in trees]
    if max(v.max() for v in base_cwks) > 1.05:
        raise ValueError("CWKS values exceed 1.05 — check compute_wks_signature in faiss_cache.py.")

    # --- Geometric Sweep ---
    geo_dists = np.zeros((len(EPS_GRID), len(trees)), dtype=np.float32)
    print("\nRunning geometric perturbation sweep...")
    print(f"{'eps':>6s} | {'p25':>9s} | {'median':>9s} | {'p75':>9s} | {'p90':>9s}")
    print("-" * 52)
    for i, eps in enumerate(EPS_GRID):
        for j, (t, v0) in enumerate(zip(trees, base_cwks)):
            v1 = tree_to_cwks(perturb_geometric(t, float(eps), rng))
            geo_dists[i, j] = faiss_l2_distance(v0, v1)
        p25, med, p75, p90 = np.percentile(geo_dists[i], [25, 50, 75, 90])
        print(f"{eps:6.3f} | {p25:9.5f} | {med:9.5f} | {p75:9.5f} | {p90:9.5f}")

    # --- Topological Sweep ---
    topo_dists = np.zeros((len(P_GRID), len(trees)), dtype=np.float32)
    print("\nRunning topological perturbation sweep...")
    print(f"{'p':>6s} | {'p25':>9s} | {'median':>9s} | {'p75':>9s} | {'p90':>9s}")
    print("-" * 52)
    for i, p in enumerate(P_GRID):
        for j, (t, v0) in enumerate(zip(trees, base_cwks)):
            v1 = tree_to_cwks(perturb_topological(t, float(p), rng))
            topo_dists[i, j] = faiss_l2_distance(v0, v1)
        p25, med, p75, p90 = np.percentile(topo_dists[i], [25, 50, 75, 90])
        print(f"{p:6.3f} | {p25:9.5f} | {med:9.5f} | {p75:9.5f} | {p90:9.5f}")

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    for ax, x_vals, mat, xlabel, title, color in [
        (ax1, EPS_GRID, geo_dists, r"Geometric noise amplitude $\epsilon$", "Geometric Perturbation", "#1f77b4"),
        (ax2, P_GRID, topo_dists, r"Stub attachment fraction $p$", f"Topological Perturbation (stub len = {STUB_REL_LEN})", "#d95f02"),
    ]:
        p5, p25, med, p75, p95 = np.percentile(mat, [5, 25, 50, 75, 95], axis=1)
        ax.fill_between(x_vals, p5, p95, color=color, alpha=0.15, label="5th–95th percentile")
        ax.fill_between(x_vals, p25, p75, color=color, alpha=0.35, label="25th–75th percentile (IQR)")
        ax.plot(x_vals, med, color=color, linewidth=2.2, label="Median")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("FAISS CWKS Distance (Squared $L_2$)", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    print(f"\nSaved calibration plot to {PLOT_PATH}")
    plt.show()


if __name__ == "__main__":
    run_calibration()
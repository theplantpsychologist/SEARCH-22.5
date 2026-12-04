import os
import pickle
import sqlite3
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from database.tilings.faiss_cache import compute_wks_signature, DIMENSION
from src.engine.tree import extract_eigenvalues, EIG_COUNT, RESOLUTION

DB_CONFIGS = [(2, "none"), (3, "none"), (4, "book"), (4, "diag"), (4, "none")]
SAMPLES_PER_DB = 250
SEED = 42
OUT_PATH = "database/models/test_dbs/cwks_complexity_scaling.pdf"


def tree_to_cwks(tree: nx.Graph) -> np.ndarray:
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)


def faiss_l2_sq(v1: np.ndarray, v2: np.ndarray) -> float:
    d = v1 - v2
    return float(np.dot(d, d))


def simplify_tree(G: nx.Graph) -> nx.Graph:
    """Collapses degree-2 nodes so edge count E reflects true structural branches."""
    H = G.copy()
    changed = True
    while changed:
        changed = False
        for n in list(H.nodes()):
            if H.degree(n) == 2:
                u, v = list(H.neighbors(n))
                if not H.has_edge(u, v):
                    l1 = float(H[u][n].get("length", 1.0))
                    l2 = float(H[n][v].get("length", 1.0))
                    H.add_edge(u, v, length=l1 + l2)
                    H.remove_node(n)
                    changed = True
    return H


def stretch_one_flap(G: nx.Graph, rng: np.random.Generator, factor: float = 1.5) -> nx.Graph:
    H = G.copy()
    leaves = [n for n in H.nodes() if H.degree(n) == 1]
    if not leaves:
        return H
    leaf = int(rng.choice(leaves))
    nbr = next(H.neighbors(leaf))
    H[leaf][nbr]["length"] = float(H[leaf][nbr].get("length", 1.0)) * factor
    return H


def drop_one_flap(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    H = G.copy()
    leaves = [n for n in H.nodes() if H.degree(n) == 1]
    if len(leaves) <= 2:
        return H
    H.remove_node(int(rng.choice(leaves)))
    return H


def jitter_all_edges(G: nx.Graph, rng: np.random.Generator, eps: float = 0.20) -> nx.Graph:
    H = G.copy()
    for _, _, d in H.edges(data=True):
        d["length"] = max(1e-6, float(d.get("length", 1.0)) * rng.uniform(1.0 - eps, 1.0 + eps))
    return H


def run():
    rng = np.random.default_rng(SEED)
    trees = []
    for N, sym in DB_CONFIGS:
        path = f"database/tilings/storage/tilings_{N}_{sym}.db"
        if not os.path.exists(path):
            continue
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        rows = conn.execute(f"SELECT embedding FROM tilings ORDER BY RANDOM() LIMIT {SAMPLES_PER_DB}").fetchall()
        conn.close()
        for (blob,) in rows:
            T = simplify_tree(pickle.loads(blob))
            if T.number_of_edges() >= 3 and nx.is_connected(T):
                trees.append(T)

    E_vals, d_stretch, d_drop, d_jitter = [], [], [], []
    for T in trees:
        v0 = tree_to_cwks(T)
        E_vals.append(T.number_of_edges())
        d_stretch.append(faiss_l2_sq(v0, tree_to_cwks(stretch_one_flap(T, rng, 1.5))))
        d_drop.append(faiss_l2_sq(v0, tree_to_cwks(drop_one_flap(T, rng))))
        d_jitter.append(faiss_l2_sq(v0, tree_to_cwks(jitter_all_edges(T, rng, 0.20))))

    E_arr = np.array(E_vals, dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    specs = [
        (axes[0], np.array(d_stretch), "1 Flap Stretched 1.5x", "#1f77b4"),
        (axes[1], np.array(d_drop), "1 Flap Deleted", "#d95f02"),
        (axes[2], np.array(d_jitter), "All Edges ±20% Jitter", "#2ca02c"),
    ]

    for ax, y, title, color in specs:
        mask = y > 1e-8
        lx, ly = np.log10(E_arr[mask]), np.log10(y[mask])
        slope, intercept = np.polyfit(lx, ly, 1)
        beta = -slope

        ax.scatter(E_arr[mask], y[mask], alpha=0.25, s=14, color=color)
        xs = np.linspace(E_arr.min(), E_arr.max(), 100)
        ax.plot(xs, 10 ** (intercept + slope * np.log10(xs)), "k--", lw=2, label=f"Fit: $d \\propto E^{{-{beta:.2f}}}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Simplified Tree Edge Count $E$")
        ax.set_ylabel("FAISS CWKS Squared $L_2$")
        ax.set_title(title)
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend()
        print(f"{title:24s} -> empirical decay exponent beta = {beta:.3f}")

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300)
    print(f"Saved {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    run()
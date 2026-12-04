import ast
import json
import os
import pickle
import sqlite3
import numpy as np
import pandas as pd
import networkx as nx
import faiss
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from database.tilings.faiss_cache import compute_wks_signature, DIMENSION
from src.engine.tree import extract_eigenvalues, get_proportional_tree_pos, EIG_COUNT, RESOLUTION

# Disable default matplotlib hotkeys that conflict with rating keys
plt.rcParams["keymap.save"] = []
plt.rcParams["keymap.quit"] = []

# =============================================================================
# CONFIGURATION
# =============================================================================

QUERY_LOGS_PATH = "database/logs/query_logs.csv"
DB_CONFIGS = [
    (2, "none"),
    (3, "none"),
    (3, "diag"),
    (4, "book"),
    (4, "diag"),
    (4, "none"),
]

N_PAIRS = 80                 # Total blind pairs to rate (~2-3 minutes)
SEED = 42
SEARCH_BUFFER = 400          # FAISS depth per DB to sample varied match qualities

OUT_DIR = "database/models/test_dbs"
RATINGS_CSV = os.path.join(OUT_DIR, "blind_ratings.csv")
SUMMARY_PLOT = os.path.join(OUT_DIR, "blind_cutoff_calibration.pdf")

LABELS = ["Perfect", "Good", "Acceptable", "Poor", "Terrible"]


# =============================================================================
# 1. TREE PARSING, SIMPLIFICATION & CWKS
# =============================================================================

def simplify_tree(G: nx.Graph) -> nx.Graph:
    """Collapses degree-2 vertices so edge count E reflects true branches."""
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


def tree_to_cwks(tree: nx.Graph) -> np.ndarray:
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)


def parse_logged_tree(raw_val) -> nx.Graph:
    if isinstance(raw_val, str):
        try:
            data = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            data = json.loads(raw_val)
    else:
        data = raw_val

    edges_key = "edges" if "edges" in data else "links"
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
        if u is not None and v is not None and length > 0:
            G.add_edge(u, v, length=length)
    return G


# =============================================================================
# 2. BUILD STRATIFIED REAL (QUERY, DB RESULT) PAIRS
# =============================================================================

def load_unique_queries(csv_path: str):
    df = pd.read_csv(csv_path)
    seen_sigs = set()
    queries = []

    for val in df["query tree"].dropna():
        try:
            G = simplify_tree(parse_logged_tree(val))
            if G.number_of_edges() < 3 or not nx.is_connected(G):
                continue
            cwks = tree_to_cwks(G)
            # Deduplicate repeated queries
            sig = tuple(np.round(cwks[::4], 3))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            queries.append({
                "tree": G,
                "E": G.number_of_edges(),
                "cwks": cwks,
            })
        except Exception:
            continue

    if not queries:
        raise ValueError("No valid queries parsed from query_logs.csv")
    print(f"Loaded {len(queries):,} unique logged query trees.")
    return queries


def load_faiss_dbs(db_configs):
    dbs = []
    for N, sym in db_configs:
        prefix = f"database/tilings/faiss_cache/db_{N}_{sym}"
        db_path = f"database/tilings/storage/tilings_{N}_{sym}.db"
        if not (os.path.exists(f"{prefix}_l2.index") and os.path.exists(f"{prefix}_data.pkl") and os.path.exists(db_path)):
            continue
        with open(f"{prefix}_data.pkl", "rb") as f:
            faiss_map = pickle.load(f)["faiss_map"]
        index = faiss.read_index(f"{prefix}_l2.index")
        if index.ntotal == 0:
            continue
        # Quick sanity check against unnormalized cache
        sample_vec = index.reconstruct(0)
        if float(sample_vec.max()) > 1.05:
            print(f"Warning: {prefix}_l2.index looks unnormalized (max={sample_vec.max():.2f}). Rebuild faiss_cache.py first!")
            continue
        dbs.append({"N": N, "sym": sym, "index": index, "faiss_map": faiss_map, "db_path": db_path})
        print(f"Loaded FAISS index {N}_{sym} ({index.ntotal:,} tilings)")
    if not dbs:
        raise RuntimeError("No valid FAISS caches loaded.")
    return dbs


def fetch_db_tree(db_path: str, tiling_id: int) -> nx.Graph:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    row = conn.execute("SELECT embedding FROM tilings WHERE id = ?", (int(tiling_id),)).fetchone()
    conn.close()
    return simplify_tree(pickle.loads(row[0]))


def build_blind_pairs(queries: list, dbs: list, n_pairs: int, rng: np.random.Generator):
    """
    Stratifies queries across 3 complexity buckets (simple / medium / complex)
    and samples real DB hits across 5 rank tiers (including random misses)
    so the blind set spans the full Perfect -> Terrible spectrum.
    """
    Es = np.array([q["E"] for q in queries])
    q1, q2 = np.percentile(Es, [33.3, 66.7])
    buckets = [
        [q for q in queries if q["E"] <= q1],
        [q for q in queries if q1 < q["E"] <= q2],
        [q for q in queries if q["E"] > q2],
    ]
    print(f"Query complexity strata: Simple (E<={q1:.0f}: {len(buckets[0])}), "
          f"Medium ({q1:.0f}<E<={q2:.0f}: {len(buckets[1])}), Complex (E>{q2:.0f}: {len(buckets[2])})")

    # Rank slots to cover the full quality range
    rank_slots = [0, 3, 15, 80, 300, -1]  # -1 = random DB tree (for Poor/Terrible anchor)
    pairs = []

    for i in range(n_pairs):
        bucket = buckets[i % 3]
        if not bucket:
            bucket = queries
        q = bucket[int(rng.integers(len(bucket)))]
        q_vec = q["cwks"].reshape(1, -1)

        slot = rank_slots[i % len(rank_slots)]
        if slot == -1:
            # Random DB tiling for high-distance anchor
            db = dbs[int(rng.integers(len(dbs)))]
            r_idx = int(rng.integers(db["index"].ntotal))
            db_vec = db["index"].reconstruct(r_idx)
            diff = q["cwks"] - db_vec
            dist = float(np.dot(diff, diff))
            t_id = db["faiss_map"][r_idx]
            chosen = (dist, db, t_id, -1)
        else:
            hits = []
            for db in dbs:
                k_search = min(SEARCH_BUFFER, db["index"].ntotal)
                D, I = db["index"].search(q_vec, k_search)
                for dist, idx in zip(D[0], I[0]):
                    if idx != -1:
                        hits.append((float(dist), db, db["faiss_map"][int(idx)]))
            hits.sort(key=lambda x: x[0])
            pick_rank = min(slot, len(hits) - 1)
            dist, db, t_id = hits[pick_rank]
            chosen = (dist, db, t_id, pick_rank + 1)

        dist, db, t_id, rank = chosen
        db_tree = fetch_db_tree(db["db_path"], t_id)

        pairs.append({
            "q_tree": q["tree"],
            "db_tree": db_tree,
            "q_E": q["E"],
            "db_E": db_tree.number_of_edges(),
            "cwks_dist": dist,
            "db_name": f"{db['N']}_{db['sym']}",
            "tiling_id": int(t_id),
            "rank": rank,
        })

    rng.shuffle(pairs)
    return pairs


# =============================================================================
# 3. INTERACTIVE BLIND RATING UI
# =============================================================================

def run_blind_rating_ui(pairs: list, out_csv: str):
    ratings = []
    state = {"idx": 0}

    fig, (ax_q, ax_db) = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.canvas.manager.set_window_title("Blind Match Quality Calibration")

    def draw_current():
        ax_q.clear()
        ax_db.clear()
        idx = state["idx"]
        if idx >= len(pairs):
            plt.close(fig)
            return

        p = pairs[idx]
        pos_q = get_proportional_tree_pos(p["q_tree"])
        pos_db = get_proportional_tree_pos(p["db_tree"])

        nx.draw(p["q_tree"], pos_q, ax=ax_q, with_labels=False, node_size=35, node_color="#1f77b4", edge_color="#444444", width=2.2)
        ax_q.set_title("User Query Tree", fontsize=12, fontweight="bold")
        ax_q.set_aspect("equal")
        ax_q.axis("off")

        nx.draw(p["db_tree"], pos_db, ax=ax_db, with_labels=False, node_size=35, node_color="#2ca02c", edge_color="#444444", width=2.2)
        ax_db.set_title("Retrieved Database Tree", fontsize=12, fontweight="bold")
        ax_db.set_aspect("equal")
        ax_db.axis("off")

        fig.suptitle(
            f"Pair {idx + 1} / {len(pairs)}  (Rated: {len(ratings)})\n"
            f"[1] Perfect   [2] Good   [3] Acceptable   [4] Poor   [5] Terrible   |   [u] Undo   [s] Skip   [q] Finish & Fit",
            fontsize=11,
        )
        fig.canvas.draw_idle()

    def save_progress():
        if ratings:
            pd.DataFrame(ratings).to_csv(out_csv, index=False)

    def on_key(event):
        key = (event.key or "").lower()
        idx = state["idx"]
        if key in {"1", "2", "3", "4", "5"} and idx < len(pairs):
            p = pairs[idx]
            ratings.append({
                "pair_idx": idx,
                "rating": int(key),
                "label": LABELS[int(key) - 1],
                "cwks_dist": p["cwks_dist"],
                "q_E": p["q_E"],
                "db_E": p["db_E"],
                "db_name": p["db_name"],
                "tiling_id": p["tiling_id"],
                "rank": p["rank"],
            })
            save_progress()
            state["idx"] += 1
            draw_current()
        elif key == "s" and idx < len(pairs):
            state["idx"] += 1
            draw_current()
        elif key == "u" and state["idx"] > 0:
            state["idx"] -= 1
            if ratings and ratings[-1]["pair_idx"] == state["idx"]:
                ratings.pop()
                save_progress()
            draw_current()
        elif key == "q":
            save_progress()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw_current()
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.show()
    save_progress()
    return pd.DataFrame(ratings)


# =============================================================================
# 4. EXACT 1D ORDINAL THRESHOLD FITTING (4 CUTOFFS + OPTIONAL E^alpha)
# =============================================================================

def fit_optimal_cutoffs(scores: np.ndarray, ratings: np.ndarray):
    """
    Finds the 4 ordered cutoffs c1 < c2 < c3 < c4 minimizing ordinal L1 error
    (with 0-1 mismatch tie-breaker) using exact dynamic programming.
    """
    order = np.argsort(scores)
    s = scores[order]
    y = ratings[order]
    M = len(s)
    K = 5

    # Prefix error tables: err[k, i] = cost of labeling sample i as class (k+1)
    prefix = np.zeros((K, M + 1), dtype=np.float64)
    for k in range(K):
        cls = k + 1
        sample_cost = np.abs(y - cls) + 0.1 * (y != cls)
        prefix[k, 1:] = np.cumsum(sample_cost)

    INF = 1e18
    dp = np.full((K, M + 1), INF, dtype=np.float64)
    back = np.zeros((K, M + 1), dtype=np.int32)

    # Class 1 covers [0..j)
    for j in range(1, M + 1):
        dp[0, j] = prefix[0, j]

    # Classes 2..5
    for k in range(1, K):
        for j in range(k + 1, M + 1):
            # Split point i in [k .. j-1]
            costs = dp[k - 1, k:j] + (prefix[k, j] - prefix[k, k:j])
            best_offset = int(np.argmin(costs))
            dp[k, j] = costs[best_offset]
            back[k, j] = k + best_offset

    # Backtrack 4 split indices
    splits = []
    cur = M
    for k in range(K - 1, 0, -1):
        cur = int(back[k, cur])
        splits.append(cur)
    splits.reverse()

    cutoffs = []
    for sp in splits:
        a, b = float(s[sp - 1]), float(s[sp])
        cutoffs.append(float(np.sqrt(a * b)) if (a > 0 and b > 0) else 0.5 * (a + b))

    preds = np.digitize(scores, cutoffs) + 1
    mae = float(np.mean(np.abs(preds - ratings)))
    exact_acc = float(np.mean(preds == ratings))
    within1_acc = float(np.mean(np.abs(preds - ratings) <= 1))
    rho = float(spearmanr(scores, ratings).statistic)
    return cutoffs, {"mae": mae, "exact_acc": exact_acc, "within1_acc": within1_acc, "spearman": rho}


def analyze_and_plot(df: pd.DataFrame):
    if len(df) < 10:
        print("Need at least 10 rated pairs to fit cutoffs.")
        return

    d = df["cwks_dist"].to_numpy(dtype=np.float64)
    E = df["q_E"].to_numpy(dtype=np.float64)
    y = df["rating"].to_numpy(dtype=np.int32)

    # 1. Raw CWKS (alpha = 0)
    raw_cutoffs, raw_metrics = fit_optimal_cutoffs(d, y)

    # 2. Grid-search alpha in [0, 1.5] for d * E^alpha
    alphas = np.linspace(0.0, 1.5, 61)
    best_alpha, best_cutoffs, best_metrics = 0.0, raw_cutoffs, raw_metrics
    for a in alphas:
        sc = d * (E ** a)
        cuts, met = fit_optimal_cutoffs(sc, y)
        if met["mae"] < best_metrics["mae"] - 1e-9 or (
            abs(met["mae"] - best_metrics["mae"]) < 1e-9 and met["spearman"] > best_metrics["spearman"]
        ):
            best_alpha, best_cutoffs, best_metrics = float(a), cuts, met

    print("\n" + "=" * 72)
    print(f"CALIBRATION RESULTS ({len(df)} blind ratings)")
    print("=" * 72)
    print(f"[Raw CWKS, alpha = 0.00]")
    print(f"  Spearman rho: {raw_metrics['spearman']:.3f} | Exact Acc: {raw_metrics['exact_acc']:.1%} | "
          f"Within-1: {raw_metrics['within1_acc']:.1%} | MAE: {raw_metrics['mae']:.3f}")
    print(f"  Cutoffs (Perfect | Good | Acceptable | Poor | Terrible):")
    print(f"    {[round(c, 5) for c in raw_cutoffs]}")

    print(f"\n[Complexity-Scaled CWKS * E^{best_alpha:.2f}]")
    print(f"  Spearman rho: {best_metrics['spearman']:.3f} | Exact Acc: {best_metrics['exact_acc']:.1%} | "
          f"Within-1: {best_metrics['within1_acc']:.1%} | MAE: {best_metrics['mae']:.3f}")
    print(f"  Cutoffs (Perfect | Good | Acceptable | Poor | Terrible):")
    print(f"    {[round(c, 5) for c in best_cutoffs]}")
    print("=" * 72)

    # Plot both side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    rng_j = np.random.default_rng(0)
    jitter = rng_j.uniform(-0.15, 0.15, size=len(y))

    for ax, sc, cuts, title in [
        (axes[0], d, raw_cutoffs, f"Raw CWKS (rho={raw_metrics['spearman']:.2f}, MAE={raw_metrics['mae']:.2f})"),
        (axes[1], d * (E ** best_alpha), best_cutoffs, f"Scaled CWKS * E^{best_alpha:.2f} (rho={best_metrics['spearman']:.2f}, MAE={best_metrics['mae']:.2f})"),
    ]:
        sc_plot = np.maximum(sc, 1e-6)
        scatter = ax.scatter(y + jitter, sc_plot, c=E, cmap="viridis", s=38, alpha=0.8, edgecolors="k", linewidths=0.4)
        for c in cuts:
            ax.axhline(max(c, 1e-6), color="#d62728", linestyle="--", linewidth=1.4, alpha=0.85)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xticklabels(LABELS, rotation=15)
        ax.set_ylabel("Score (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", axis="y", ls=":", alpha=0.4)

    cbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), pad=0.02)
    cbar.set_label("Query Tree Edge Count $E$")
    plt.savefig(SUMMARY_PLOT, dpi=300, bbox_inches="tight")
    print(f"Saved summary plot to {SUMMARY_PLOT}")
    plt.show()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    queries = load_unique_queries(QUERY_LOGS_PATH)
    dbs = load_faiss_dbs(DB_CONFIGS)
    pairs = build_blind_pairs(queries, dbs, n_pairs=N_PAIRS, rng=rng)

    df_ratings = run_blind_rating_ui(pairs, RATINGS_CSV)
    if os.path.exists(RATINGS_CSV):
        df_ratings = pd.read_csv(RATINGS_CSV)
        analyze_and_plot(df_ratings)
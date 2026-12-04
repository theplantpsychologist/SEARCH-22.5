import os
import ast
import json
import csv
import time
import sqlite3
import pickle

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA

# --- Core Engine & Embedding Imports ---
from src.engine.tree import extract_eigenvalues, resample_tree, EIG_COUNT, RESOLUTION
from database.tilings.faiss_cache import DIMENSION, E_SWEEP, TWO_VARIANCE


# =============================================================================
# 1. CWKS EMBEDDING & MASS-DISTRIBUTION METRIC
# =============================================================================

def compute_cwks_base(eigenvalues, dim=DIMENSION):
    """Cumulative Wave Kernel Signature (mass-normalized CDF)."""
    is_1d = eigenvalues.ndim == 1
    if is_1d:
        eigenvalues = eigenvalues.reshape(1, -1)

    signatures = np.zeros((eigenvalues.shape[0], dim), dtype=np.float32)
    valid_mask = eigenvalues > 1e-6
    safe_eigs = np.where(valid_mask, eigenvalues, 1.0)
    log_eigs = np.log(safe_eigs)

    for j, e in enumerate(E_SWEEP):
        band_pass = np.exp(-((e - log_eigs) ** 2) / TWO_VARIANCE)
        band_pass = np.where(valid_mask, band_pass, 0.0)
        signatures[:, j] = np.sum(band_pass, axis=1)

    cumulative = np.cumsum(signatures, axis=1)
    row_max = cumulative[:, -1:]
    row_max[row_max == 0] = 1.0
    cdf = cumulative / row_max
    return cdf[0] if is_1d else cdf


def compute_mean_pairwise_geodesic(orig_tree, resolution=0.04):
    """
    Mass-weighted expected geodesic distance between two random points on the
    unit-length tree. Low values = bushy/multi-flap; high values = elongated/linear.
    """
    G = resample_tree(orig_tree, max_norm_length=resolution)
    nodes = list(G.nodes())
    n = len(nodes)
    if n <= 1:
        return 0.0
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
    p = (p / p_sum) if p_sum > 0 else (np.ones(n, dtype=np.float64) / n)

    D = np.zeros((n, n), dtype=np.float64)
    for u, dist_dict in nx.all_pairs_dijkstra_path_length(G, weight="norm_length"):
        i = idx[u]
        for v, dist_val in dist_dict.items():
            D[i, idx[v]] = dist_val

    return float(p @ D @ p)


# =============================================================================
# 2. TREE PARSERS (QUERY CSV, DBs, & LANDMARK JSONs)
# =============================================================================

def dict_to_nx_tree(tree_dict):
    """Converts {'nodes': [...], 'edges': [{'u', 'v', 'length'}]} to an nx.Graph."""
    G = nx.Graph()
    for node in tree_dict.get("nodes", []):
        G.add_node(node["id"])
    for edge in tree_dict.get("edges", []):
        u = edge.get("u", edge.get("source"))
        v = edge.get("v", edge.get("target"))
        length = float(edge.get("length", 1.0))
        if length > 0:
            G.add_edge(u, v, length=length, weight=1.0 / length)
    return G


def load_db_trees(N, symmetry, max_samples=None):
    """Loads trees from tilings_{N}_{symmetry}.db (exhaustively if max_samples is None)."""
    db_path = f"database/tilings/storage/tilings_{N}_{symmetry}.db"
    if not os.path.exists(db_path):
        print(f"  Warning: {db_path} not found, skipping.")
        return []

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    limit_clause = f" ORDER BY RANDOM() LIMIT {max_samples}" if max_samples is not None else ""
    try:
        cursor.execute(f"SELECT id, embedding FROM tilings{limit_clause}")
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        cursor.execute(f"SELECT id, embedding FROM tiling{limit_clause}")
        rows = cursor.fetchall()
    finally:
        conn.close()

    return [(row[0], pickle.loads(row[1])) for row in rows]


def load_query_trees_from_csv(query_csv_path, max_samples=3000, seed=42):
    rng = np.random.default_rng(seed)
    valid_dicts = []

    with open(query_csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            tree_str = None
            for cell in row:
                s = cell.strip()
                if s.startswith("{'nodes'") or s.startswith('{"nodes"'):
                    tree_str = s
                    break
            if tree_str is not None:
                valid_dicts.append(tree_str)

    print(f"Found {len(valid_dicts)} query rows with stored trees in {query_csv_path}.")
    if len(valid_dicts) > max_samples:
        chosen_idx = rng.choice(len(valid_dicts), size=max_samples, replace=False)
        valid_dicts = [valid_dicts[i] for i in chosen_idx]

    trees = []
    for s in valid_dicts:
        try:
            d = ast.literal_eval(s) if s.startswith("{'") else json.loads(s)
            G = dict_to_nx_tree(d)
            if G.number_of_edges() >= 1 and nx.is_connected(G):
                trees.append(G)
        except Exception:
            continue

    print(f"Parsed {len(trees)} valid connected query trees.")
    return trees


def load_landmark_tree(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict_to_nx_tree(data)


# =============================================================================
# 3. JOINT PCA DATA GENERATION (EXPORTS CSVs)
# =============================================================================

def run_joint_pca_analysis(
    query_csv_path="query_logs.csv",
    crane_json_path="crane_tree.json",
    dragon_json_path="dragon_tree.json",
    db_sample_cap=2000,
    query_samples=3000,
    seed=42,
):
    # (N, symmetry, group_label, max_samples) -> None means exhaustive
    db_configs = [
        (2, "none", "2_none", None),          # Exhaustive
        (3, "none", "3_none", db_sample_cap),
        (4, "none", "4_none", db_sample_cap),
    ]

    db_eigs, db_mean_geo, db_groups, db_labels = [], [], [], []

    print("--- Loading Joint Database Configs ---")
    t0 = time.time()
    for N, sym, group_label, cap in db_configs:
        loaded = load_db_trees(N, sym, max_samples=cap)
        if not loaded:
            continue
        print(f"  N={N}, sym={sym:4s} -> {len(loaded):5d} trees (group='{group_label}')")
        for t_id, tree in loaded:
            db_eigs.append(extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION))
            db_mean_geo.append(compute_mean_pairwise_geodesic(tree, resolution=0.04))
            db_groups.append(group_label)
            db_labels.append(f"{N}{sym[0]}_{t_id}")

    print(f"Extracted {len(db_eigs)} total DB trees in {time.time() - t0:.1f}s.")
    X_db = compute_cwks_base(np.array(db_eigs, dtype=np.float32), dim=DIMENSION)

    # Fit PCA on the joint database space
    pca = PCA()
    Z_db = pca.fit_transform(X_db)

    # Project User Queries
    query_trees = load_query_trees_from_csv(query_csv_path, max_samples=query_samples, seed=seed)
    print(f"Extracting CWKS for {len(query_trees)} query trees...")
    q_eigs = [extract_eigenvalues(t, eig_count=EIG_COUNT, resolution=RESOLUTION) for t in query_trees]
    X_q = compute_cwks_base(np.array(q_eigs, dtype=np.float32), dim=DIMENSION)
    Z_q = pca.transform(X_q)

    # Project Landmarks (Crane & Dragon)
    landmarks = []
    for name, path in [("Crane", "crane_tree.json"), ("Dragon", "dragon_tree.json"),("Sea urchin", "sea_urchin_tree.json"),("Centipede", "centipede_tree.json"),("Dog", "dog_tree.json"),("Kangaroo", "kangaroo_tree.json")]:
        if path and os.path.exists(path):
            ltree = load_landmark_tree(path)
            leigs = extract_eigenvalues(ltree, eig_count=EIG_COUNT, resolution=RESOLUTION)
            lcwks = compute_cwks_base(leigs, dim=DIMENSION).reshape(1, -1)
            lz = pca.transform(lcwks)[0]
            lgeo = compute_mean_pairwise_geodesic(ltree, resolution=0.04)
            landmarks.append({
                "group": f"landmark_{name.lower()}",
                "label": name,
                "pc1": float(lz[0]),
                "pc2": float(lz[1]),
                "mean_geodesic": lgeo,
            })
        else:
            print(f"Warning: Landmark file not found: {path}")

    # Export Points CSV
    points_csv = "pca_joint_points.csv"
    rows_out = []
    for i in range(len(Z_db)):
        rows_out.append({
            "group": db_groups[i],
            "label": db_labels[i],
            "pc1": float(Z_db[i, 0]),
            "pc2": float(Z_db[i, 1]),
            "mean_geodesic": float(db_mean_geo[i]),
        })
    for i in range(len(Z_q)):
        rows_out.append({
            "group": "query",
            "label": f"q_{i}",
            "pc1": float(Z_q[i, 0]),
            "pc2": float(Z_q[i, 1]),
            "mean_geodesic": "",
        })
    rows_out.extend(landmarks)

    with open(points_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "label", "pc1", "pc2", "mean_geodesic"])
        writer.writeheader()
        writer.writerows(rows_out)

    # Export Explained Variance CSV
    var_csv = "pca_joint_variance.csv"
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    with open(var_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pc", "explained_variance_ratio", "cumulative_variance_ratio"])
        writer.writeheader()
        for k in range(len(cum_var)):
            writer.writerow({
                "pc": k + 1,
                "explained_variance_ratio": float(pca.explained_variance_ratio_[k]),
                "cumulative_variance_ratio": float(cum_var[k]),
            })

    print(f"Saved joint PCA points to {points_csv} and variance to {var_csv}")
    return points_csv, var_csv


# =============================================================================
# 4. SEPARATE PLOTTING FUNCTION (IMPORTS CSVs -> SAVES PDF)
# =============================================================================
def _plot_hdr_contours(
    ax, x, y, color,
    probs=(0.75, 0.50, 0.25),
    filled=True,
    alphas=(0.12, 0.20, 0.30),
    linewidth=1.5,
    zorder=3,
):
    """
    Plots 2D KDE Highest Density Region (HDR) contours enclosing `probs` of the data.
    Returns (xmin, xmax, ymin, ymax) of the outermost contour for tight axis framing.
    """
    if len(x) < 15:
        return None

    # Trim extreme 1% tails before KDE so bandwidth isn't distorted
    mask = (
        (x >= np.percentile(x, 1)) & (x <= np.percentile(x, 99)) &
        (y >= np.percentile(y, 1)) & (y <= np.percentile(y, 99))
    )
    xc, yc = (x[mask], y[mask]) if np.sum(mask) >= 15 else (x, y)

    kde = gaussian_kde(np.vstack([xc, yc]))
    z_pts = kde(np.vstack([xc, yc]))

    # Density thresholds enclosing 75%, 50%, 25% of points (ascending order)
    thresholds = sorted([float(np.quantile(z_pts, 1.0 - p)) for p in probs])

    pad_x = 0.15 * (xc.max() - xc.min() + 1e-6)
    pad_y = 0.15 * (yc.max() - yc.min() + 1e-6)
    xg = np.linspace(xc.min() - pad_x, xc.max() + pad_x, 120)
    yg = np.linspace(yc.min() - pad_y, yc.max() + pad_y, 120)
    X, Y = np.meshgrid(xg, yg)
    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

    if filled:
        levels = thresholds + [float(Z.max()) * 1.05]
        rgba_colors = [to_rgba(color, a) for a in alphas]
        ax.contourf(X, Y, Z, levels=levels, colors=rgba_colors, zorder=zorder)
        # Subtle outer outline so overlapping regions stay easy to trace
        ax.contour(
            X, Y, Z, levels=thresholds[:1],
            colors=[to_rgba(color, 0.55)], linewidths=0.9, zorder=zorder + 0.1,
        )
    else:
        ax.contour(
            X, Y, Z, levels=thresholds,
            colors=color, linewidths=linewidth, alpha=0.9, zorder=zorder,
        )

    # Bounding box of the outermost ring (thresholds[0])
    in_ring = Z >= thresholds[0]
    if not np.any(in_ring):
        return None
    return float(X[in_ring].min()), float(X[in_ring].max()), float(Y[in_ring].min()), float(Y[in_ring].max())

def plot_joint_pca_from_csv(
    points_csv="pca_joint_points.csv",
    var_csv="pca_joint_variance.csv",
    output_pdf="pca_joint_analysis.pdf",
    max_pcs_shown=10,
):
    df = pd.read_csv(points_csv)
    df_var = pd.read_csv(var_csv)

    db = df[df["group"].isin(["2_none", "3_none", "4_none"])]
    q = df[df["group"] == "query"]
    landmarks = df[df["group"].str.startswith("landmark_")]

    pc1_var = df_var.loc[df_var["pc"] == 1, "explained_variance_ratio"].iloc[0] * 100
    pc2_var = df_var.loc[df_var["pc"] == 2, "explained_variance_ratio"].iloc[0] * 100

    # Slightly narrower figsize + larger fonts keeps text readable when scaled to page width
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    TITLE_FS = 20
    LABEL_FS = 16
    TICK_FS = 12
    LEGEND_FS = 14

    # --- PANEL A: 2/3/4 none (filled HDR) vs. User Queries (black HDR rings) ---
    db_styles = [
        ("2_none", "#2a9d8f", "N=2"),
        ("3_none", "#3a86ff", "N=3"),
        ("4_none", "#d62828", "N=4"),
    ]

    ax1.scatter(
        q["pc1"], q["pc2"],
        color="#000000", alpha=0.06, s=7, edgecolors="none", rasterized=True, zorder=1,
    )

    ring_bounds = []
    legend_handles = []

    for grp, color, lbl in db_styles:
        sub = df[df["group"] == grp]
        if sub.empty:
            continue
        bbox = _plot_hdr_contours(
            ax1, sub["pc1"].values, sub["pc2"].values,
            color=color, probs=(0.75, 0.50, 0.25), filled=True,
            alphas=(0.12, 0.20, 0.30), zorder=3,
        )
        if bbox is not None:
            ring_bounds.append(bbox)
        legend_handles.append(
            Patch(facecolor=to_rgba(color, 0.28), edgecolor=to_rgba(color, 0.75), label=lbl)
        )

    q_bbox = _plot_hdr_contours(
        ax1, q["pc1"].values, q["pc2"].values,
        color="#000000", probs=(0.75, 0.50, 0.25), filled=False,
        linewidth=1.8, zorder=5,
    )
    if q_bbox is not None:
        ring_bounds.append(q_bbox)
    legend_handles.append(
        Line2D([0], [0], color="#000000", linewidth=2.0, label="User Queries")
    )

    ax1.set_title("(a) Density Overlap (25/50/75% HDR)", fontsize=TITLE_FS, pad=10)
    ax1.set_xlabel(f"PC1 ({pc1_var:.1f}% var)", fontsize=LABEL_FS)
    ax1.set_ylabel(f"PC2 ({pc2_var:.1f}% var)", fontsize=LABEL_FS)
    ax1.tick_params(labelsize=TICK_FS)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(handles=legend_handles, loc="upper right", fontsize=LEGEND_FS, frameon=True, framealpha=0.92)

    # Tight framing around all rings (2% padding)
    if ring_bounds:
        rx_min = min(b[0] for b in ring_bounds)
        rx_max = max(b[1] for b in ring_bounds)
        ry_min = min(b[2] for b in ring_bounds)
        ry_max = max(b[3] for b in ring_bounds)
        rpad_x = 0.02 * (rx_max - rx_min)
        rpad_y = 0.02 * (ry_max - ry_min)
        ax1.set_xlim(rx_min - rpad_x, rx_max + rpad_x)
        ax1.set_ylim(ry_min - rpad_y, ry_max + rpad_y)
    ax1.set_aspect("equal", adjustable="datalim")

    # --- PANEL B: Mass-Distribution Landscape + Crane & Dragon Landmarks ---
    c_vals = db["mean_geodesic"].astype(float)
    vmin, vmax = np.percentile(c_vals, 2), np.percentile(c_vals, 98)

    sc = ax2.scatter(
        db["pc1"], db["pc2"],
        c=c_vals, cmap="viridis", vmin=vmin, vmax=vmax,
        alpha=0.45, s=9, edgecolors="none", rasterized=True,
    )
    cbar = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label(r"Mean Geodesic Dist. ($\bar{d}$)", fontsize=LABEL_FS - 1)
    cbar.ax.tick_params(labelsize=TICK_FS - 1)

    landmark_styles = {
        "Crane":  {"marker": "*", "color": "#fbff0b", "s": 110, "xytext": (0, -11), "va": "top"},
        "Dragon": {"marker": "*", "color": "#00ff04", "s": 110, "xytext": (13, 11),  "va": "bottom"},
        "Centipede": {"marker": "X", "color": "#ff473a", "s": 110, "xytext": (0, 13),  "va": "bottom"},
        "Sea urchin": {"marker": "X", "color": "#a206d6", "s": 110, "xytext": (-7, 16),  "va": "bottom"},
        "Dog": {"marker": "h", "color": "#a5760f", "s": 110, "xytext": (0, 13),  "va": "bottom"},
        "Kangaroo": {"marker": "h", "color": "#edc272", "s": 110, "xytext": (-25, -11),  "va": "top"},
    }
    for _, row in landmarks.iterrows():
        st = landmark_styles.get(
            row["label"],
            {"marker": "o", "color": "red", "s": 110, "xytext": (0, 12), "va": "bottom"},
        )
        ax2.scatter(
            row["pc1"], row["pc2"],
            marker=st["marker"], color=st["color"], s=st["s"],
            edgecolors="black", linewidths=1.2, zorder=6,
        )
        ax2.annotate(
            row["label"],
            (row["pc1"], row["pc2"]),
            xytext=st["xytext"], textcoords="offset points",
            ha="center", va=st["va"],
            fontsize=11.5, fontweight="bold", color="black",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="black", alpha=0.88),
            zorder=7,
        )

    ax2.set_title("(b) Tree Shape Distribution", fontsize=TITLE_FS, pad=10)
    ax2.set_xlabel(f"PC1 ({pc1_var:.1f}% var)", fontsize=LABEL_FS)
    ax2.set_ylabel(f"PC2 ({pc2_var:.1f}% var)", fontsize=LABEL_FS)
    ax2.tick_params(labelsize=TICK_FS)
    ax2.grid(True, linestyle="--", alpha=0.3)

    # Tighter framing on Panel B (2.5th-97.5th percentile + 2% padding)
    x_lo, x_hi = np.percentile(db["pc1"].values, [0.3, 99.7])
    y_lo, y_hi = np.percentile(db["pc2"].values, [0.3, 99.7])
    ax2.set_xlim(x_lo - 0.02 * (x_hi - x_lo), x_hi + 0.02 * (x_hi - x_lo))
    ax2.set_ylim(y_lo - 0.02 * (y_hi - y_lo), y_hi + 0.02 * (y_hi - y_lo))
    ax2.set_aspect("equal", adjustable="datalim")

    # --- PANEL C: Explained Variance Curve ---
    sub_var = df_var[df_var["pc"] <= max_pcs_shown]
    pcs = sub_var["pc"].values
    indiv = sub_var["explained_variance_ratio"].values * 100
    cumul = sub_var["cumulative_variance_ratio"].values * 100

    ax3.bar(pcs, indiv, color="#457b9d", alpha=0.75, label="Individual PC")
    ax3.plot(pcs, cumul, color="#1d3557", marker="o", linewidth=2.4, markersize=6, label="Cumulative")
    ax3.axhline(90, color="#6c757d", linestyle=":", linewidth=1.4, alpha=0.75)
    ax3.text(max_pcs_shown + 0.3, 91.5, "90%", fontsize=11, color="#6c757d", ha="right")

    ax3.set_title("(c) PCA Explained Variance", fontsize=TITLE_FS, pad=10)
    ax3.set_xlabel("Principal Component", fontsize=LABEL_FS)
    ax3.set_ylabel("Variance Explained (%)", fontsize=LABEL_FS)
    ax3.set_xticks(pcs)
    ax3.set_ylim(0, 105)
    ax3.tick_params(labelsize=TICK_FS)
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend(loc="center right", fontsize=LEGEND_FS, frameon=True, framealpha=0.92)

    plt.tight_layout(w_pad=0.7)
    plt.savefig(output_pdf, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved joint PCA figure to {output_pdf}")
if __name__ == "__main__":
    # Step 1: Compute joint PCA and export CSVs

    points_csv, var_csv = run_joint_pca_analysis(
        query_csv_path="database/logs/query_logs.csv",       # Update with your query CSV path
        crane_json_path="crane_tree.json",     # Update if in a subfolder
        dragon_json_path="dragon_tree.json",   # Update if in a subfolder
        db_sample_cap=3000,
        query_samples=3000,
    )

    points_csv = "pca_joint_points.csv"
    var_csv = "pca_joint_variance.csv"

    # Step 2: Independently load CSVs and render PDF
    plot_joint_pca_from_csv(
        points_csv=points_csv,
        var_csv=var_csv,
        output_pdf="pca.pdf",
    )
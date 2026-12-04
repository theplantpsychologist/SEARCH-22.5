import os
import sqlite3
import pickle
import time
import csv

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr, wasserstein_distance
from scipy.ndimage import gaussian_filter1d

# --- Core Engine & Embedding Imports ---
from src.engine.tree import extract_eigenvalues, resample_tree, EIG_COUNT, RESOLUTION
from database.tilings.faiss_cache import DIMENSION, E_SWEEP, TWO_VARIANCE


# =============================================================================
# 1. CWKS EMBEDDING
# =============================================================================

def compute_cwks_base(eigenvalues, dim=DIMENSION):
    """Cumulative Wave Kernel Signature (mass-normalized CDF)."""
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

    cumulative = np.cumsum(signatures, axis=1)
    row_max = cumulative[:, -1:]
    row_max[row_max == 0] = 1.0
    cdf = cumulative / row_max
    return cdf[0] if is_1d else cdf


# =============================================================================
# 2. PAIRWISE GEODESIC MASS DISTRIBUTION
# =============================================================================

def extract_pairwise_geodesic_dist(orig_tree, resolution=RESOLUTION):
    """
    Resamples the tree and returns (pair_dists, pair_weights) representing the
    mass-weighted distribution of all-pairs geodesic distances (total length = 1.0).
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

    return D.ravel(), np.outer(p, p).ravel()


# =============================================================================
# 3. RADIAL CORRELATION STUDY RUNNER (EXPORTS CSV)
# =============================================================================

def run_radial_correlation_study(
    N=4,
    symmetry="diag",
    n_sources=100,
    n_per_source=50,
    max_cwks_dist=0.4,
    geodesic_resolution=RESOLUTION,
    seed=42,
):
    np.random.seed(seed)
    db_path = f"database/tilings/storage/tilings_{N}_{symmetry}.db"

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT id, embedding FROM tilings")
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        cursor.execute("SELECT id, embedding FROM tiling")
        rows = cursor.fetchall()
    finally:
        conn.close()

    num_trees = len(rows)
    if num_trees < n_per_source + 1:
        raise ValueError(f"Not enough trees in {db_path} ({num_trees} found).")

    print(f"Loaded {num_trees} trees from {db_path}. Computing CWKS matrix...")
    t0 = time.time()
    all_eigs = np.zeros((num_trees, EIG_COUNT), dtype=np.float32)
    for idx, (_, tree_bytes) in enumerate(rows):
        tree = pickle.loads(tree_bytes)
        all_eigs[idx] = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
        if (idx + 1) % 2000 == 0 or (idx + 1) == num_trees:
            print(f"  Eigenvalues [{idx + 1}/{num_trees}] ({time.time() - t0:.1f}s)", end="\r")

    X_cwks = compute_cwks_base(all_eigs, dim=DIMENSION)
    print(f"\nCWKS matrix ready in {time.time() - t0:.1f}s. Sampling radial pairs...")

    # Sample n_sources random source trees and radiate outward from 0.0 to max_cwks_dist
    n_sources = min(n_sources, num_trees)
    source_indices = np.random.choice(num_trees, size=n_sources, replace=False)
    target_dists = np.linspace(0.0, max_cwks_dist, n_per_source)

    pairs = []  # list of (src_idx, tgt_idx, cwks_dist)
    for src_idx in source_indices:
        dists = np.linalg.norm(X_cwks - X_cwks[src_idx], axis=1)
        dists[src_idx] = np.inf  # exclude self

        for target_d in target_dists:
            best_j = int(np.argmin(np.abs(dists - target_d)))
            actual_d = float(dists[best_j])
            if np.isfinite(actual_d) and actual_d <= max_cwks_dist * 1.05:
                pairs.append((int(src_idx), best_j, actual_d))
                dists[best_j] = np.inf  # avoid selecting the same neighbor twice for this source

    needed_indices = set()
    for i, j, _ in pairs:
        needed_indices.add(i)
        needed_indices.add(j)

    print(f"Selected {len(pairs)} radial pairs across {len(needed_indices)} unique trees.")
    print("Precomputing pairwise geodesic distributions for selected trees...")

    geo_cache = {}
    t1 = time.time()
    for count, idx in enumerate(needed_indices, start=1):
        orig_tree = pickle.loads(rows[idx][1])
        geo_cache[idx] = extract_pairwise_geodesic_dist(orig_tree, resolution=geodesic_resolution)
        if count % 500 == 0 or count == len(needed_indices):
            print(f"  Geodesic dists [{count}/{len(needed_indices)}] ({time.time() - t1:.1f}s)", end="\r")

    print(f"\nEvaluating {len(pairs)} pairs...")
    results = []
    t2 = time.time()
    for pair_idx, (i, j, dist_cwks) in enumerate(pairs, start=1):
        d_a, w_a = geo_cache[i]
        d_b, w_b = geo_cache[j]

        w_pairwise = float(wasserstein_distance(d_a, d_b, u_weights=w_a, v_weights=w_b))
        results.append({
            "id_a": rows[i][0],
            "id_b": rows[j][0],
            "dist_CWKS": dist_cwks,
            "pairwise_geodesic_w1": w_pairwise,
        })

        if pair_idx % 250 == 0 or pair_idx == len(pairs):
            print(f"  Evaluated [{pair_idx}/{len(pairs)}] pairs ({time.time() - t2:.1f}s)", end="\r")

    csv_filename = f"spectral_correlation_cwks_radial_N{N}_{symmetry}.csv"
    fieldnames = ["id_a", "id_b", "dist_CWKS", "pairwise_geodesic_w1"]
    with open(csv_filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved {len(results)} radial pairs to {csv_filename}")
    return csv_filename


# =============================================================================
# 4. SEPARATE PLOTTING FUNCTION (IMPORTS CSV -> SAVES PDF)
# =============================================================================

def plot_correlation_from_csv(
    csv_filename,
    output_pdf="spectral_correlation_cwks_radial.pdf",
    n_bins=25,
    smooth_sigma=1.2,
    max_cwks_dist=0.4,
):
    df = pd.read_csv(csv_filename)
    x_raw = df["dist_CWKS"].values.astype(float)
    y_raw = df["pairwise_geodesic_w1"].values.astype(float)

    r_val, _ = pearsonr(x_raw, y_raw)
    rho_val, _ = spearmanr(x_raw, y_raw)

    color = "#1d3557"
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    # 1. Raw scatter points (outliers above y_top will be clipped cleanly by ylim)
    ax.scatter(
        x_raw,
        y_raw,
        color=color,
        alpha=0.10,
        s=10,
        edgecolors="none",
        rasterized=True,
        label=f"Tree pairs ($n={len(df):,}$)",
        zorder=2,
    )

    # 2. Even linear slices across [0, max_cwks_dist]
    bin_edges = np.linspace(0.0, min(max_cwks_dist, float(np.max(x_raw))), n_bins + 1)
    bin_centers, means, p05, p25, p75, p95 = [], [], [], [], [], []
    for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (x_raw >= b0) & (x_raw <= b1)
        if np.sum(mask) >= 10:
            bin_centers.append(np.mean(x_raw[mask]))
            means.append(np.mean(y_raw[mask]))
            p05.append(np.percentile(y_raw[mask], 5))
            p25.append(np.percentile(y_raw[mask], 25))
            p75.append(np.percentile(y_raw[mask], 75))
            p95.append(np.percentile(y_raw[mask], 95))

    bin_centers = np.array(bin_centers)
    mean_s = gaussian_filter1d(np.array(means), sigma=smooth_sigma, mode="nearest")
    p05_s = gaussian_filter1d(np.array(p05), sigma=smooth_sigma, mode="nearest")
    p25_s = gaussian_filter1d(np.array(p25), sigma=smooth_sigma, mode="nearest")
    p75_s = gaussian_filter1d(np.array(p75), sigma=smooth_sigma, mode="nearest")
    p95_s = gaussian_filter1d(np.array(p95), sigma=smooth_sigma, mode="nearest")

    # Shared x-domain for both percentile bands and slice mean
    x_grid = np.linspace(bin_centers[0], bin_centers[-1], 200)
    ax.fill_between(
        x_grid,
        np.interp(x_grid, bin_centers, p05_s),
        np.interp(x_grid, bin_centers, p95_s),
        color=color, alpha=0.12, linewidth=0,
        label="5th–95th percentile",
        zorder=1,
    )
    ax.fill_between(
        x_grid,
        np.interp(x_grid, bin_centers, p25_s),
        np.interp(x_grid, bin_centers, p75_s),
        color=color, alpha=0.24, linewidth=0,
        label="IQR (25th–75th)",
        zorder=1,
    )
    ax.plot(
        x_grid,
        np.interp(x_grid, bin_centers, mean_s),
        color=color,
        linewidth=2.4,
        label=rf"Slice mean ($r={r_val:.2f},\ \rho={rho_val:.2f}$)",
        zorder=3,
    )

    # Clip outlier scatter points while keeping all error bands comfortably visible
    y_top = float(np.max(p95_s)) * 1.12
    ax.set_xlim(0.0, max_cwks_dist)
    ax.set_ylim(0.0, y_top)

    ax.set_title("Spectral Distance vs Tree Similarity", fontsize=20, pad=14)
    ax.set_xlabel(r"CWKS Distance ($L_2$)", fontsize=16)
    ax.set_ylabel(r"Pairwise Geodesic Distance ($W_1$)", fontsize=16)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=12, frameon=True, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(output_pdf, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved radial CWKS correlation plot to {output_pdf}")


if __name__ == "__main__":
    N_VAL = 4
    SYM = "diag"

    # Step 1: Radial sampling (100 sources x 50 neighbors = 5,000 pairs)
    csv_file = run_radial_correlation_study(
        N=N_VAL,
        symmetry=SYM,
        n_sources=100,
        n_per_source=50,
        max_cwks_dist=0.4,
        geodesic_resolution=RESOLUTION,
    )

    # Step 2: Independently load CSV and render PDF
    plot_correlation_from_csv(
        csv_filename=csv_file,
        output_pdf=f"spectral_correlation_cwks_radial_N{N_VAL}_{SYM}.pdf",
        n_bins=25,
        smooth_sigma=1.2,
        max_cwks_dist=0.4,
    )
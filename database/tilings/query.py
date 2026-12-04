"""
Query Pipeline: Tree -> FAISS -> Megaplot

Searches the exact tiling database for the closest matching trees using FAISS. 
Maintains a raw NumPy cache of the database to allow for instant, query-time 
weighting of the eigenvalues without permanent DB mutation.
"""

import os
import math
import pickle
import time
import numpy as np
import networkx as nx
import random
import faiss
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from sqlalchemy import create_engine, Column, Integer, LargeBinary, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# Pipeline Imports
from src.engine.tiling2cp import load_frozen_blob, build_crease_pattern, add_hinges
from src.engine.cp225 import canonicalize, unfreeze
from src.engine.fold225 import cp_to_fold, fold_to_cp
from src.engine.tree import extract_eigenvalues, get_proportional_tree_pos, EIG_COUNT, RESOLUTION
from database.tilings.build_tilings import decompress_edges, Topology, Tiling
from database.tilings.faiss_cache import compute_wks_signature, E_SWEEP

# =============================================================================
# FEDERATED QUERY FUNCTION
# =============================================================================

EDGE_RATIO_WEIGHT = 1.85


def simplified_edge_count(tree: nx.Graph) -> int:
    """Edge count after collapsing degree-2 vertices (exact for trees, O(|V|))."""
    deg2 = sum(1 for _, d in tree.degree() if d == 2)
    return max(1, tree.number_of_edges() - deg2)


def compute_match_score(cwks_dist: float, q_edges: int, db_edges: int) -> float:
    """Composite match quality score (lower is better)."""
    safe_dist = max(float(cwks_dist), 1e-6)
    safe_q = max(int(q_edges), 1)
    safe_db = max(int(db_edges), 1)
    return math.log10(safe_dist) + EDGE_RATIO_WEIGHT * abs(math.log(safe_db / safe_q))
def query_tilings(query_tree, db_configs=[(4, 'none'), (4, 'diag'), (3, 'none')], n=5, pool_size=50):
    """
    Federated CWKS FAISS search with optional edge-ratio score reranking.
    If pool_size <= n, preserves pure CWKS distance ordering and only attaches `score`.
    """
    n = max(1, int(n))
    pool_size = max(n, int(pool_size) if pool_size is not None else 50)
    q_edges = simplified_edge_count(query_tree)

    raw_query_eig = extract_eigenvalues(query_tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    base_hkt = compute_wks_signature(raw_query_eig).astype('float32')
    base_hkt_2d = np.array([base_hkt])

    all_raw_hits = []
    search_buffer = max(pool_size, n * 10)
    print(f"\nFederated Search across {len(db_configs)} databases (n={n}, pool_size={pool_size})...")

    for N, sym in db_configs:
        prefix = f"database/tilings/faiss_cache/db_{N}_{sym}"
        try:
            with open(f"{prefix}_data.pkl", 'rb') as f:
                cache_data = pickle.load(f)

            faiss_map = cache_data['faiss_map']
            index = faiss.read_index(f"{prefix}_l2.index")
            if index.ntotal == 0:
                continue

            D, I = index.search(base_hkt_2d, min(search_buffer, index.ntotal))
            for dist, idx in zip(D[0], I[0]):
                if idx != -1:
                    all_raw_hits.append({
                        'distance': float(dist),
                        'tiling_id': faiss_map[int(idx)],
                        'N': N,
                        'symmetry': sym,
                        'score': None,
                    })
        except Exception as e:
            print(f"Warning: Failed to search FAISS cache for DB {N}_{sym}. Error: {e}")

    all_raw_hits.sort(key=lambda x: x['distance'])

    active_sessions = {}

    def get_session(N, sym):
        if (N, sym) not in active_sessions:
            db_uri = f'sqlite:///database/tilings/storage/tilings_{N}_{sym}.db'
            engine = create_engine(db_uri)
            active_sessions[(N, sym)] = sessionmaker(bind=engine)()
        return active_sessions[(N, sym)]

    results = []
    seen_fast_hashes = set()
    seen_canonical_cps = set()

    preprocess = 0
    add_hinges_time = 0
    fold_time = 0
    tree_time = 0
    packing_time = 0

    try:
        # Pool & rerank top `pool_size` CWKS candidates using only stored trees (no CP/fold work)
        if pool_size > n and len(all_raw_hits) > 1:
            pool_hits = all_raw_hits[:pool_size]
            fallback_hits = all_raw_hits[pool_size:]

            by_db = {}
            for hit in pool_hits:
                by_db.setdefault((hit['N'], hit['symmetry']), []).append(hit)

            for (N, sym), db_hits in by_db.items():
                session = get_session(N, sym)
                ids = [h['tiling_id'] for h in db_hits]
                emb_rows = session.query(Tiling.id, Tiling.embedding).filter(Tiling.id.in_(ids)).all()
                emb_map = dict(emb_rows)

                for h in db_hits:
                    emb_bytes = emb_map.get(h['tiling_id'])
                    if emb_bytes is not None:
                        db_tree = pickle.loads(emb_bytes)
                        db_edges = simplified_edge_count(db_tree)
                        h['score'] = compute_match_score(h['distance'], q_edges, db_edges)
                    else:
                        h['score'] = float('inf')

            pool_hits.sort(key=lambda x: x['score'])
            ordered_hits = pool_hits + fallback_hits
        else:
            ordered_hits = all_raw_hits

        print("Filtering top hits for unique Crease Patterns...")
        for hit in ordered_hits:
            t0 = time.time()
            if len(results) >= n:
                break

            N, sym = hit['N'], hit['symmetry']
            t_id = hit['tiling_id']
            session = get_session(N, sym)

            tiling = session.query(Tiling).filter_by(id=t_id).first()
            if not tiling:
                continue
            topo = session.query(Topology).filter_by(id=tiling.topology_id).first()
            blob = pickle.loads(tiling.tiling_blob)
            loaded_G, loaded_pos, loaded_faces = load_frozen_blob(blob)

            # TIER 1: Fast Algebraic Deduplication (Intra-DB)
            fast_hash = (N, topo.binary_state, frozenset(loaded_pos.items()))
            if fast_hash in seen_fast_hashes:
                continue
            seen_fast_hashes.add(fast_hash)

            G_raw = nx.Graph()
            G_raw.add_edges_from(decompress_edges(topo.binary_state, N))
            nx.set_node_attributes(G_raw, {node: node for node in G_raw.nodes()}, 'pos')
            cp = build_crease_pattern(loaded_G, loaded_pos, loaded_faces, N=N)

            # TIER 2: Slow Geometric Deduplication (Inter-DB)
            canonical_tuple = canonicalize(cp)
            if canonical_tuple in seen_canonical_cps:
                continue
            seen_canonical_cps.add(canonical_tuple)

            t1 = time.time()
            preprocess += (t1 - t0)

            cp = add_hinges(cp)
            t2 = time.time()
            add_hinges_time += (t2 - t1)
            fold = cp_to_fold(cp)
            t3 = time.time()
            fold_time += (t3 - t2)
            res_tree, packing = fold.get_tree_and_packing(include_packing=True)
            t4 = time.time()
            tree_time += (t4 - t3)
            res_packing = fold_to_cp(packing[0], inst_graph=packing[1], mv_reference=cp)
            t5 = time.time()
            packing_time += (t5 - t4)

            score = hit['score']
            if score is None:
                score = compute_match_score(hit['distance'], q_edges, simplified_edge_count(res_tree))

            results.append({
                'rank': len(results) + 1,
                'distance': hit['distance'],
                'score': float(score),
                'N': N,
                'symmetry': sym,
                'topology_id': topo.id if topo else None,
                'tiling_id': tiling.id,
                'G_raw': G_raw,
                'G_solved': loaded_G,
                'pos_solved': loaded_pos,
                'cp': cp,
                'fold': fold,
                'tree': res_tree,
                'packing': res_packing
            })
    finally:
        for s in active_sessions.values():
            s.close()

    print(
        score,
        f"Preprocessing Time: {preprocess:.4f}s,\n"
        f" Add Hinges Time: {add_hinges_time:.4f}s,\n"
        f" Fold Time: {fold_time:.4f}s,\n"
        f" Tree Time: {tree_time:.4f}s,\n"
        f" Packing Time: {packing_time:.4f}s"
    )
    return results
# =============================================================================
# 4. VISUALIZATION & MEGAPLOT
# =============================================================================
COLORS = {
    'rm': 'red', 'rv': 'blue', 'av': 'blue', 'hm': 'red', 
    'hv': 'blue', 'h': 'grey', 'v': 'blue', 'm': 'red', 'b': 'black'
}

def draw_cp_ax(ax, cp):
    """Draws the Crease Pattern on a Matplotlib axis"""
    for t, x1, y1, x2, y2 in cp.render():
        ax.plot([x1, x2], [y1, y2], color=COLORS.get(t, 'grey'), 
                lw=(1 if t in {'h','hv','hm'} else 2), zorder=2, alpha=0.7)
    ax.set_aspect('equal')
    ax.axis('off')

def draw_fold_ax(ax, fold, alpha_base=0.05):
    """Draws the transparent, centered Folded State on a Matplotlib axis"""
    rendered_faces, multiplicities = fold.render()
    xs, ys = [], []
    
    for j, face in enumerate(rendered_faces):
        polygon = Polygon(face, closed=True, 
                          alpha=1 - ((1 - alpha_base) ** multiplicities[j]), 
                          facecolor='blue', edgecolor='black', linewidth=0.5)
        ax.add_patch(polygon)
        for p in face:
            xs.append(p[0])
            ys.append(p[1])
            
    if xs and ys:
        cx = (max(xs) + min(xs)) / 2
        cy = (max(ys) + min(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys)) / 2
        
        ax.set_xlim(cx - span - 0.1, cx + span + 0.1)
        ax.set_ylim(cy - span - 0.1, cy + span + 0.1)
        
    ax.set_aspect('equal')
    ax.axis('off')

def plot_query_megaplot(results, query_tree=None):
    """
    A megaplot mapping (Topology -> Tiling -> CP -> Fold -> Output Tree) for each result.
    """
    n = len(results)
    if n == 0:
        plt.show()
        return

    fig, axes = plt.subplots(n, 6, figsize=(20, 4 * n))
    if n == 1: axes = [axes]
    
    col_titles = ["1. Topology", "2. Exact Tiling", "3. Crease Pattern", "4. Folded State", "5. Resulting Tree", "6. Profile Match"]
    
    if query_tree is not None:
        raw_query_eig = extract_eigenvalues(query_tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
        query_cwks = compute_wks_signature(raw_query_eig)
    
    t_scales = E_SWEEP
    for i, res in enumerate(results):
        ax_topo, ax_tile, ax_cp, ax_fold, ax_tree, ax_hkt = axes[i]
        
        if i == 0:
            for ax, title in zip(axes[i], col_titles):
                ax.set_title(title, fontsize=14, fontweight='bold')
                
        # 1. Topology
        if query_tree is not None:
            ax_topo.text(0.05, 0.95, f"Weighted L2 Dist: {res['distance']:.5f}\nTopology ID: {res['topology_id']}\nTiling ID: {res['tiling_id']}\nN={res['N']}, Sym={res['symmetry']}",
                         transform=ax_topo.transAxes, fontsize=10, verticalalignment='top', color='red')
        nx.draw(res['G_raw'], pos=nx.get_node_attributes(res['G_raw'], 'pos'), 
                ax=ax_topo, node_size=0, node_color='black', edge_color='gray')
        ax_topo.set_aspect('equal')
        
        # 2. Exact Tiling
        S2 = math.sqrt(2) / 2.0
        pos_float = {u: (float(v.x) + S2*(float(v.y)-float(v.w)), 
                         float(v.z) + S2*(float(v.y)+float(v.w))) 
                     for u, v in res['pos_solved'].items()}
        
        for u, v in res['G_solved'].edges():
            ax_tile.plot([pos_float[u][0], pos_float[v][0]], 
                         [pos_float[u][1], pos_float[v][1]], 'b-', lw=1.5)
        for u in res['G_solved'].nodes():
            ax_tile.plot(pos_float[u][0], pos_float[u][1], 'ko', markersize=3)
        ax_tile.set_aspect('equal')
        ax_tile.axis('off')
        
        # 3. Crease Pattern
        draw_cp_ax(ax_cp, res['cp'])
        
        # 4. Folded State
        draw_fold_ax(ax_fold, res['fold'])
        
        # 5. Output Tree
        pos_out = get_proportional_tree_pos(res['tree'])
        nx.draw(res['tree'], pos_out, with_labels=False, node_color='green', edge_color='gray', ax=ax_tree, node_size=20)
        ax_tree.set_aspect('equal')

        # 6. Plot heat profile (Now plots raw CWKS)
        if query_tree is not None:
            ax_hkt.plot(t_scales, query_cwks, 'k--', label="User Query", alpha=0.7)
        
        res_eig = extract_eigenvalues(res['tree'], eig_count=EIG_COUNT, resolution=RESOLUTION)
        res_cwks = compute_wks_signature(res_eig)
        
        ax_hkt.plot(t_scales, res_cwks, 'b-', label="Database Result")
        ax_hkt.set_xlabel("Log-Energy Level (e)")
        ax_hkt.set_ylabel("Cumulative Spectral Mass")
        
        if i == 0: ax_hkt.legend()

    plt.tight_layout()
    plt.show()

# =============================================================================
# USAGE EXAMPLE
# =============================================================================
if __name__ == "__main__":
    from src.engine.tree import random_tree
    tree = random_tree(n=20)
    results = query_tilings(tree, db_configs=[
        (3,"diag")
        ], n=5)
    plot_query_megaplot(results, query_tree=tree)
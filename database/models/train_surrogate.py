import os
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sqlalchemy import create_engine, text

from database.tilings.faiss_cache import (
    compute_wks_signature,
    DIMENSION,
    extract_eigenvalues,
    EIG_COUNT,
    RESOLUTION,
)

# =============================================================================
# 1. DEVICE, BITSTRING & CWKS UTILITIES
# =============================================================================

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("Using Apple Silicon GPU (MPS)")
    else:
        dev = torch.device("cpu")
        print("GPU not available. Using CPU.")
    return dev


def num_internal_edges(N: int) -> int:
    return 4 * (N ** 2) - 2 * N


def unpack_binary_state(blob: bytes, num_bits: int) -> np.ndarray:
    """Converts a Topology.binary_state byte blob into a float32 0/1 vector."""
    val = int.from_bytes(blob, byteorder="big")
    bit_str = bin(val)[2:].zfill(num_bits)
    return np.fromiter((1.0 if c == "1" else 0.0 for c in bit_str), dtype=np.float32, count=num_bits)


def tree_to_cwks(tree) -> np.ndarray:
    """Converts a NetworkX tree to a normalized 64D CWKS vector."""
    eigs = extract_eigenvalues(tree, eig_count=EIG_COUNT, resolution=RESOLUTION)
    return compute_wks_signature(eigs, dim=DIMENSION).astype(np.float32)


# =============================================================================
# 2. QUERY-SPACE SCORING FUNCTION
# =============================================================================

class QuerySpaceScorer:
    """
    Scores CWKS vectors by unmet user demand in 10D PCA space:
        Score(v) = query_affinity(v) / (db_density(v) + lam)
    """
    def __init__(self, query_cwks: np.ndarray, db_cwks: np.ndarray, n_pca: int = 10, k: int = 15, lam: float = 0.25):
        self.k = k
        self.lam = lam

        self.pca = PCA(n_components=min(n_pca, db_cwks.shape[1]))
        db_proj = self.pca.fit_transform(db_cwks)
        query_proj = self.pca.transform(query_cwks)

        self.query_tree = cKDTree(query_proj)
        self.db_tree = cKDTree(db_proj)

        q_dists, _ = self.query_tree.query(query_proj, k=min(k + 1, len(query_proj)))
        self.sigma_q = float(np.median(q_dists[:, 1:])) + 1e-6

        db_dists, _ = self.db_tree.query(db_proj[:min(10000, len(db_proj))], k=min(k + 1, len(db_proj)))
        self.sigma_d = float(np.median(db_dists[:, 1:])) + 1e-6

    def score(self, cwks_vectors: np.ndarray) -> np.ndarray:
        single = cwks_vectors.ndim == 1
        if single:
            cwks_vectors = cwks_vectors[None, :]

        proj = self.pca.transform(cwks_vectors)

        q_dists, _ = self.query_tree.query(proj, k=min(self.k, self.query_tree.n))
        d_q = q_dists.mean(axis=1) if q_dists.ndim > 1 else q_dists
        query_affinity = np.exp(-0.5 * (d_q / self.sigma_q) ** 2)

        db_dists, _ = self.db_tree.query(proj, k=min(self.k, self.db_tree.n))
        d_db = db_dists.mean(axis=1) if db_dists.ndim > 1 else db_dists
        db_density = np.exp(-0.5 * (d_db / self.sigma_d) ** 2)

        scores = (query_affinity / (db_density + self.lam)).astype(np.float32)
        return scores[0] if single else scores


# =============================================================================
# 3. DATA LOADING & DATASET (TRUE DB ONLY, READ-ONLY)
# =============================================================================

def load_training_data(db_path: str, N: int, max_rows: int = None):
    """
    Reads (topology_id, binary_state, pickled_tree) from tilings_{N}_{symmetry}.db (read-only)
    and computes normalized 64D CWKS targets via faiss_cache.compute_wks_signature.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"True database not found: {db_path}")

    engine = create_engine(f"sqlite:///file:{db_path}?mode=ro&uri=true")
    num_bits = num_internal_edges(N)

    query = """
        SELECT top.id, top.binary_state, til.embedding
        FROM tilings til
        JOIN topologies top ON til.topology_id = top.id
        WHERE top.status = 1
    """
    if max_rows is not None:
        query += f" LIMIT {int(max_rows)}"

    print(f"Loading training data from {db_path}...", flush=True)
    t0 = time.time()
    topo_ids, X_list, Y_list = [], [], []

    with engine.connect() as conn:
        for idx, (t_id, bin_state, emb_blob) in enumerate(conn.execute(text(query)), start=1):
            tree = pickle.loads(emb_blob)
            cwks = tree_to_cwks(tree)
            topo_ids.append(t_id)
            X_list.append(unpack_binary_state(bin_state, num_bits))
            Y_list.append(cwks)

            if idx % 10000 == 0:
                print(f"  Processed {idx:,} tilings ({time.time() - t0:.1f}s)...", flush=True)

    engine.dispose()

    if not Y_list:
        raise ValueError(f"No valid tilings (status=1) found in {db_path}.")

    Y = np.stack(Y_list).astype(np.float32)

    # Guard against unnormalized WKS bugs
    if float(Y.max()) > 1.05 or float(Y.min()) < -0.05:
        raise ValueError(
            f"CWKS targets out of expected [0, 1] range (min={Y.min():.3f}, max={Y.max():.3f}). "
            "Check compute_wks_signature in faiss_cache.py."
        )

    print(
        f"Loaded {len(Y):,} tilings across {len(set(topo_ids)):,} unique topologies in {time.time() - t0:.1f}s "
        f"(CWKS range: [{Y.min():.3f}, {Y.max():.3f}]).",
        flush=True,
    )
    return np.array(topo_ids, dtype=np.int64), np.stack(X_list).astype(np.float32), Y


class TopologyDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# =============================================================================
# 4. LIGHTWEIGHT SURROGATE MODEL
# =============================================================================

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class TopologySurrogateMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = DIMENSION, hidden_dim: int = 256, num_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.head(self.blocks(self.in_proj(x)))


# =============================================================================
# 5. TRAINING LOOP (LIVE LOSS + LATEST & BEST CHECKPOINTS)
# =============================================================================

def train_surrogate(
    N: int,
    symmetry: str,
    X: np.ndarray,
    Y_cwks: np.ndarray,
    topo_ids: np.ndarray,
    query_cwks: np.ndarray = None,
    mode: str = "cwks",
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_fraction: float = 0.15,
    save_dir: str = "database/models/surrogates",
):
    os.makedirs(save_dir, exist_ok=True)
    device = get_device()

    if mode == "scalar":
        assert query_cwks is not None, "query_cwks is required when mode='scalar'"
        scorer = QuerySpaceScorer(query_cwks=query_cwks, db_cwks=Y_cwks)
        Y = scorer.score(Y_cwks)[:, None]
        output_dim = 1
    else:
        Y = Y_cwks
        output_dim = Y_cwks.shape[1]

    # Group-aware train/test split by topology_id (prevents leakage across tilings of same topology)
    unique_topos = np.unique(topo_ids)
    rng = np.random.default_rng(42)
    rng.shuffle(unique_topos)
    split_idx = int(len(unique_topos) * (1.0 - val_fraction))
    train_topos = set(unique_topos[:split_idx])

    train_mask = np.array([tid in train_topos for tid in topo_ids])
    X_train, Y_train = X[train_mask], Y[train_mask]
    X_test, Y_test = X[~train_mask], Y[~train_mask]

    train_loader = DataLoader(TopologyDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TopologyDataset(X_test, Y_test), batch_size=batch_size * 2, shuffle=False)

    model = TopologySurrogateMLP(input_dim=X.shape[1], output_dim=output_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    latest_path = os.path.join(save_dir, f"surrogate_{N}_{symmetry}_{mode}_latest.pt")
    best_path = os.path.join(save_dir, f"surrogate_{N}_{symmetry}_{mode}_best.pt")
    best_test_loss = float("inf")

    print(f"\nTraining Surrogate [{N}_{symmetry} | mode={mode}] | Train: {len(X_train):,} | Test: {len(X_test):,}")
    print("-" * 78)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(bx)
        train_loss = train_loss_sum / len(X_train)
        scheduler.step()

        model.eval()
        test_loss_sum = 0.0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                test_loss_sum += criterion(pred, by).item() * len(bx)
        test_loss = test_loss_sum / len(X_test)

        ckpt = {
            "epoch": epoch,
            "N": N,
            "symmetry": symmetry,
            "mode": mode,
            "input_dim": X.shape[1],
            "output_dim": output_dim,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "test_loss": test_loss,
        }
        torch.save(ckpt, latest_path)

        is_best = test_loss < best_test_loss
        if is_best:
            best_test_loss = test_loss
            torch.save(ckpt, best_path)

        flag = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.1f}s{flag}"
        )

    print("-" * 78)
    print(f"Done! Best Test Loss: {best_test_loss:.6f} (saved to {best_path})")
    return model, best_path


# =============================================================================
# 6. FAST INFERENCE: RANK PENDING TOPOLOGIES
# =============================================================================

@torch.no_grad()
def rank_candidate_topologies(checkpoint_path: str, binary_states: list, scorer: QuerySpaceScorer = None, batch_size: int = 4096):
    device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    num_bits = ckpt["input_dim"]

    model = TopologySurrogateMLP(input_dim=num_bits, output_dim=ckpt["output_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    X = np.stack([unpack_binary_state(b, num_bits) for b in binary_states])
    preds = []
    for i in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[i : i + batch_size]).to(device)
        preds.append(model(bx).detach().cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    if ckpt["mode"] == "scalar":
        scores = preds.squeeze(-1)
    else:
        assert scorer is not None, "Provide a QuerySpaceScorer to rank predicted CWKS vectors."
        scores = scorer.score(preds)

    return np.argsort(-scores), scores


# =============================================================================
# MAIN: TRAIN ON TRUE DATABASES
# =============================================================================

if __name__ == "__main__":
    CONFIGS = [
        # (4, "book"),
        (4, "diag"),
        (3, "none"),
        (4, "none"),
    ]
    MODE = "cwks"
    EPOCHS = 200
    BATCH_SIZE = 256

    for N, SYMMETRY in CONFIGS:
        db_path = f"database/tilings/storage/tilings_{N}_{SYMMETRY}.db"
        topo_ids, X, Y_cwks = load_training_data(db_path, N=N)
        train_surrogate(
            N=N,
            symmetry=SYMMETRY,
            X=X,
            Y_cwks=Y_cwks,
            topo_ids=topo_ids,
            mode=MODE,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
        )
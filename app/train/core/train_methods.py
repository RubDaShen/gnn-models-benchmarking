from __future__ import annotations

import io
import math
import pickle
import time
from typing import Sequence

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from app.config.config import Config
from app.featurizer.featurizer import Featurized
from app.train.utils.functions import set_seed, _metrics
from app.model.gnn import GNN


def train_gnn(conv_type: str, train_set, valid_set, test_set, in_dim: int,
              y_mean: float, y_std: float, seed: int, cfg: Config) -> dict:
    """Train one GNN and measure accuracy, training time and per-molecule latency."""
    set_seed(seed)
    model = GNN(conv_type, in_dim, cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = torch.nn.MSELoss()

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=256)
    test_loader = DataLoader(test_set, batch_size=256)

    def standardize(y):
        """Target standardization uses train statistics only."""
        return (y - y_mean) / y_std

    best_val, best_state, waited = float("inf"), None, 0
    t0 = time.perf_counter()
    for _ in range(cfg.epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(cfg.device)
            optimizer.zero_grad()
            loss = criterion(model(batch.x, batch.edge_index, batch.batch),
                             standardize(batch.y))
            loss.backward()
            optimizer.step()

        # validation RMSE, standardized scale, used only to pick the checkpoint
        model.eval()
        sse, count = 0.0, 0
        with torch.no_grad():
            for batch in valid_loader:
                batch = batch.to(cfg.device)
                target = standardize(batch.y)
                sse += F.mse_loss(model(batch.x, batch.edge_index, batch.batch),
                                  target, reduction="sum").item()
                count += target.numel()
        val_rmse = math.sqrt(sse / max(count, 1))

        if val_rmse < best_val - 1e-4:
            best_val = val_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    train_time = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    # test predictions, back on the logS scale
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(cfg.device)
            preds.append(model(batch.x, batch.edge_index, batch.batch).cpu().numpy())
            targets.append(batch.y.cpu().numpy())
    preds = np.vstack(preds).ravel() * y_std + y_mean
    targets = np.vstack(targets).ravel()

    # latency: one molecule per call, matching how the backend serves requests.
    # Featurization is excluded here and measured separately, so the GNN and the
    # Random Forest are timed at exactly the same boundary.
    single = DataLoader(test_set, batch_size=1)
    with torch.no_grad():
        for i, batch in enumerate(single):  # warmup
            model(batch.to(cfg.device).x, batch.edge_index, batch.batch)
            if i >= 9:
                break
        t0 = time.perf_counter()
        for batch in single:
            batch = batch.to(cfg.device)
            model(batch.x, batch.edge_index, batch.batch)
        infer_ms = (time.perf_counter() - t0) / max(len(test_set), 1) * 1000.0

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {conv_type}: {n_params:,} parameters | "
          f"{buffer.getbuffer().nbytes / 1024:.1f} KiB serialized")

    return _metrics(conv_type, targets, preds, train_time, infer_ms)


def train_rf(features: Featurized, tr: Sequence[int], te: Sequence[int],
             seed: int, cfg: Config) -> dict:
    """Train the Random Forest baseline and measure the same quantities.

    Note the forest gets no validation-based selection, following standard
    practice, so both it and the GNN weights are fitted on the same 80% split.
    """
    x_train, y_train = features.fingerprints[tr], features.targets[tr]
    x_test, y_test = features.fingerprints[te], features.targets[te]

    forest = RandomForestRegressor(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=-1)
    t0 = time.perf_counter()
    forest.fit(x_train, y_train)
    train_time = time.perf_counter() - t0
    predictions = forest.predict(x_test)

    def time_one_at_a_time(estimator) -> float:
        for k in range(min(10, len(x_test))):  # warmup
            estimator.predict(x_test[k:k + 1])
        t = time.perf_counter()
        for k in range(len(x_test)):
            estimator.predict(x_test[k:k + 1])
        return (time.perf_counter() - t) / max(len(x_test), 1) * 1000.0

    # Headline figure: same configuration used for training (n_jobs=-1).
    infer_ms = time_one_at_a_time(forest)

    # Two reference points that put that figure in context. At batch size 1 the
    # measurement is dominated by framework dispatch overhead, not arithmetic:
    # a single-threaded forest is faster, and predicting the whole test set in
    # one call is faster still by two orders of magnitude.
    sequential = RandomForestRegressor(
        n_estimators=cfg.rf_trees, random_state=seed, n_jobs=1
    ).fit(x_train, y_train)
    infer_ms_seq = time_one_at_a_time(sequential)

    t = time.perf_counter()
    forest.predict(x_test)
    infer_ms_batched = (time.perf_counter() - t) / len(x_test) * 1000.0

    print(f"  RF latency (ms/molecule): n_jobs=-1 one-at-a-time {infer_ms:.3f} | "
          f"n_jobs=1 one-at-a-time {infer_ms_seq:.3f} | batched {infer_ms_batched:.4f}")

    depths = [e.get_depth() for e in forest.estimators_]
    nodes = sum(e.tree_.node_count for e in forest.estimators_)
    size_mb = len(pickle.dumps(forest)) / 1024 ** 2
    print(f"  RF: {len(forest.estimators_)} trees | mean depth {np.mean(depths):.1f} "
          f"| {nodes:,} nodes | {size_mb:.1f} MB serialized")

    return _metrics("RF (baseline)", y_test, predictions, train_time, infer_ms)


def measure_featurization(features: Featurized, te: Sequence[int], cfg: Config) -> None:
    """Cost of SMILES -> features per molecule, for both pipelines.

    This is the preprocessing excluded from the latency figures above. Reporting
    it separately is what makes the two models comparable end to end.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg.morgan_radius, fpSize=cfg.morgan_bits
    )
    graph_featurizer = None
    if cfg.featurizer == "deepchem":
        from deepchem.feat import MolGraphConvFeaturizer

        graph_featurizer = MolGraphConvFeaturizer(use_edges=True)

    smiles = [features.smiles[i] for i in te]

    for s in smiles[:10]:  # warmup
        if graph_featurizer is not None:
            graph_featurizer.featurize([s])
        generator.GetFingerprint(Chem.MolFromSmiles(s))

    graph_times, fp_times = [], []
    for s in smiles:
        if graph_featurizer is not None:
            t0 = time.perf_counter()
            graph_featurizer.featurize([s])
            graph_times.append((time.perf_counter() - t0) * 1000.0)

        # the fingerprint route includes parsing, so both sides start from SMILES
        t0 = time.perf_counter()
        fp = generator.GetFingerprint(Chem.MolFromSmiles(s))
        arr = np.zeros((cfg.morgan_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fp_times.append((time.perf_counter() - t0) * 1000.0)

    if graph_times:
        print(f"[featurization] graph: {np.mean(graph_times):.4f} ms/molecule "
              f"(median {np.median(graph_times):.4f})")
    print(f"[featurization] Morgan + RDKit parse: {np.mean(fp_times):.4f} ms/molecule "
          f"(median {np.median(fp_times):.4f})")

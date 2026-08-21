"""
ChemiTech - Aqueous solubility benchmark on AqSolDB.

Compares three graph neural network architectures (GCN, GAT, GraphSAGE) against a
Random Forest over Morgan fingerprints, under a Bemis-Murcko scaffold split, across
five seeds. Reports predictive accuracy (RMSE, MAE, R2) and operational cost
(training time, per-molecule inference latency, model size).

This is the code behind the CIIS 2026 paper "Graph Neural Networks for Molecular
Property Prediction in a 3D Mobile Application for Learning Atomic Interactions".

> Usage

    python main.py                      # full run: 5 seeds, ~30-45 min on CPU
    python main.py --smoke              # quick check: 250 molecules, 1 seed, 8 epochs
    python main.py --featurizer native  # RDKit featurizer instead of DeepChem

> Outputs (written to ./resultados_benchmark/)

    entorno.csv             - library versions and thread configuration
    resultados_crudos.csv   - one row per (model, seed)
    resultados_resumen.csv  - mean +/- sd per model
    predicciones_test.csv   - one row per (model, seed, test molecule)

The output filenames and column names are deliberately frozen: they are the schema
of the result files published alongside the paper. Do not rename them.

> Reproducibility note

Accuracy metrics are deterministic and reproduce exactly given the same library
versions: the scaffold split is deterministic and every seed is fixed. Timing
metrics are not reproducible across machines - they depend on CPU, thread count
and system load. See the README for the environment behind the published numbers.
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Sequence

import pandas as pd

from app.config.config import Config, smoke_config
from app.featurizer.featurizer import featurize_dataset
from app.load.utils.functions import load_dataset
from app.report.methods import environment_record, summarize, describe_split
from app.train.core.train_methods import train_gnn, train_rf, measure_featurization

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TensorFlow logs

import torch

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


# |: 1. Data loading
# See "load" package.

# |: 2. Featurization: SMILES -> molecular graph, and SMILES -> Morgan fingerprint
# See "featurizer" package.

# |: 3. Bemis-Murcko scaffold split (deterministic)
def scaffold_split(
        scaffolds: Sequence[str], cfg: Config
) -> tuple[list[int], list[int], list[int]]:
    """Split indices by Bemis-Murcko scaffold, largest groups into train first.

    Deterministic: groups are ordered by size, ties broken by lowest index. No
    scaffold appears in more than one split, so the test set is made of core ring
    structures the model never saw.
    """
    groups: dict[str, list[int]] = {}
    for i, scaffold in enumerate(scaffolds):
        groups.setdefault(scaffold, []).append(i)

    ordered = sorted(groups.values(), key=lambda idx: (len(idx), -min(idx)), reverse=True)

    n = len(scaffolds)
    train_cut = cfg.frac_train * n
    valid_cut = (cfg.frac_train + cfg.frac_valid) * n
    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    for idx in ordered:
        if len(train) + len(idx) > train_cut:
            if len(train) + len(valid) + len(idx) > valid_cut:
                test += idx
            else:
                valid += idx
        else:
            train += idx
    return train, valid, test


# |: 4. Model
# See "gnn" package.

# |: 5. Training and evaluation
# See "train" package.

# |: 6. Reporting
# See "report" package.

# |: 7. Entry point
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true",
                   help="quick check on 250 molecules, 1 seed, 8 epochs")
    p.add_argument("--dataset", default=Config.dataset_csv, help="path to the AqSolDB CSV")
    p.add_argument("--featurizer", choices=("deepchem", "native"),
                   default=Config.featurizer,
                   help="deepchem reproduces the published numbers")
    p.add_argument("--outdir", default=Config.outdir, help="where to write the CSVs")
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads (default: all cores, as published). "
                        "Latency figures depend strongly on this.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(dataset_csv=args.dataset, featurizer=args.featurizer, outdir=args.outdir)
    if args.smoke:
        cfg = smoke_config(cfg)
        print(">>> SMOKE MODE: subset, 1 seed, few epochs. Not a scientific result.")

    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    os.makedirs(cfg.outdir, exist_ok=True)

    print("=" * 72)
    print("ChemiTech - aqueous solubility benchmark (AqSolDB)")
    print(f"featurizer={cfg.featurizer} | seeds={list(cfg.seeds)} | "
          f"epochs={cfg.epochs} | hidden={cfg.hidden} | device={cfg.device}")
    env = environment_record()
    print(f"[environment] {env}")
    pd.Series(env).to_csv(os.path.join(cfg.outdir, "entorno.csv"))
    print("=" * 72)

    df = load_dataset(cfg)
    if args.smoke:
        df = df.sample(n=min(250, len(df)), random_state=42).reset_index(drop=True)
    print(f"[data] {len(df)} molecules (SMILES + logS)")

    features = featurize_dataset(df, cfg)
    tr, va, te = scaffold_split(features.scaffolds, cfg)
    describe_split(features, tr, va, te)
    measure_featurization(features, te, cfg)

    in_dim = features.graphs[0].x.shape[1]
    y_mean = float(features.targets[tr].mean())
    y_std = float(features.targets[tr].std() + 1e-8)
    train_set = [features.graphs[i] for i in tr]
    valid_set = [features.graphs[i] for i in va]
    test_set = [features.graphs[i] for i in te]

    rows, per_molecule = [], []
    for seed in cfg.seeds:
        print(f"\n----- seed {seed} -----")
        results = [
            train_gnn(conv, train_set, valid_set, test_set, in_dim, y_mean, y_std, seed, cfg)
            for conv in ("GCN", "GAT", "GraphSAGE")
        ]
        results.append(train_rf(features, tr, te, seed, cfg))

        for result in results:
            result["semilla"] = seed
            print(f"  {result['modelo']:<14} RMSE={result['RMSE']:.3f}  "
                  f"MAE={result['MAE']:.3f}  R2={result['R2']:.3f}  "
                  f"t_train={result['t_entren_s']:.2f}s  "
                  f"t_infer={result['t_infer_ms']:.3f}ms")
            y_true, y_pred = result.pop("_y_true"), result.pop("_y_pred")
            for k, idx in enumerate(te):
                per_molecule.append({
                    "modelo": result["modelo"],
                    "semilla": seed,
                    "smiles": features.smiles[idx],
                    "n_atomos": int(features.graphs[idx].x.shape[0]),
                    "aciclica": features.scaffolds[idx] == "",
                    "y_true": float(y_true[k]),
                    "y_pred": float(y_pred[k]),
                    "residuo": float(y_pred[k] - y_true[k]),
                })
            rows.append(result)

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    raw.to_csv(os.path.join(cfg.outdir, "resultados_crudos.csv"), index=False)
    summary.to_csv(os.path.join(cfg.outdir, "resultados_resumen.csv"), index=False)
    pd.DataFrame(per_molecule).to_csv(
        os.path.join(cfg.outdir, "predicciones_test.csv"), index=False)

    print("\n" + "=" * 72)
    print(f"SUMMARY (mean ± sd over {len(cfg.seeds)} seeds) - logS scale")
    print("=" * 72)
    print(summary.to_string(index=False))
    print(f"\nWritten to ./{cfg.outdir}/")
    print("Lower RMSE = more accurate. Lower t_infer_ms = more viable in real time.")


if __name__ == "__main__":
    main()
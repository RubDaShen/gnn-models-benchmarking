from __future__ import annotations

import os

import pandas as pd

from app.config.config import Config
from app.load.config.values import _SMILES_ALIASES, _TARGET_ALIASES


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pick out the SMILES and logS columns without assuming exact names."""
    lower = {c.lower().strip(): c for c in df.columns}
    smi_col = next((lower[c] for c in _SMILES_ALIASES if c in lower), None)
    y_col = next((lower[c] for c in _TARGET_ALIASES if c in lower), None)
    if smi_col is None or y_col is None:
        raise ValueError(
            f"Could not find SMILES/solubility columns. Found: {list(df.columns)}"
        )
    out = df[[smi_col, y_col]].copy()
    out.columns = ["smiles", "logS"]
    out["logS"] = pd.to_numeric(out["logS"], errors="coerce")
    return out.dropna(subset=["smiles", "logS"]).reset_index(drop=True)


def load_dataset(cfg: Config) -> pd.DataFrame:
    """Load AqSolDB from the local CSV."""
    if not os.path.exists(cfg.dataset_csv):
        raise SystemExit(
            f"\nDataset not found at '{cfg.dataset_csv}'.\n"
            "Download the curated AqSolDB release (Sorkun et al., 2019) and save it\n"
            f"there, or pass --dataset with the path to your copy.\n"
            "See the README for the exact source and the expected columns.\n"
        )
    print(f"[data] reading {cfg.dataset_csv}")
    return _normalize_columns(pd.read_csv(cfg.dataset_csv))

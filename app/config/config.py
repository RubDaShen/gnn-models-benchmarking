from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence


# |: Configuration
@dataclass(frozen=True)
class Config:
    """
    Every hyperparameter behind the published results.

    The three GNNs share an identical architecture and training schedule; only
    the convolution operator differs. That is what makes the comparison fair.
    """

    # data
    dataset_csv: str = "dataset/AqSolDB_v1.0_min.csv"
    featurizer: str = "deepchem"          # "deepchem" (published) or "native"
    frac_train: float = 0.80
    frac_valid: float = 0.10
    frac_test: float = 0.10

    # training
    seeds: Sequence[int] = (42, 43, 44, 45, 46)
    epochs: int = 150                      # upper bound; early stopping fires first
    patience: int = 25                     # epochs without validation improvement
    batch_size: int = 64
    learning_rate: float = 1e-3

    # GNN architecture (shared by GCN, GAT and GraphSAGE)
    hidden: int = 64
    dropout: float = 0.3
    gat_heads: int = 4                     # hidden must be divisible by this

    # Random Forest baseline
    rf_trees: int = 300
    morgan_bits: int = 2048
    morgan_radius: int = 2

    # runtime
    device: str = "cpu"                    # CPU only: this mirrors the backend
    outdir: str = "resultados_benchmark"

    def __post_init__(self) -> None:
        if self.hidden % self.gat_heads:
            raise ValueError("hidden must be divisible by gat_heads")


def smoke_config(cfg: Config) -> Config:
    """Fast sanity check. Not a scientific result."""
    return Config(**{**asdict(cfg), "seeds": (42,), "epochs": 8, "patience": 5})

from __future__ import annotations

import math
import random

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _metrics(name: str, y_true, y_pred, train_time: float, infer_ms: float) -> dict:
    return {
        "modelo": name,
        "RMSE": math.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "t_entren_s": train_time,
        "t_infer_ms": infer_ms,
        "_y_true": np.asarray(y_true).ravel(),
        "_y_pred": np.asarray(y_pred).ravel(),
    }

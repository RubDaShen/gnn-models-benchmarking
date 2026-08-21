from __future__ import annotations

import sys

import pandas as pd
import torch

from app.featurizer.featurizer import Featurized


def environment_record() -> dict:
    """Everything a reader needs to know why the timings came out as they did."""
    import deepchem
    import rdkit
    import sklearn
    import torch_geometric

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "rdkit": rdkit.__version__,
        "deepchem": deepchem.__version__,
        "scikit-learn": sklearn.__version__,
        "cuda_disponible": torch.cuda.is_available(),
        "hilos_torch": torch.get_num_threads(),
    }


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- sd per model, in a fixed row order."""
    columns = ["RMSE", "MAE", "R2", "t_entren_s", "t_infer_ms"]
    rows = []
    for name in ("GCN", "GAT", "GraphSAGE", "RF (baseline)"):
        group = raw[raw["modelo"] == name]
        if group.empty:
            continue
        rows.append({"modelo": name, **{
            c: f"{group[c].mean():.3f} ± {group[c].std(ddof=0):.3f}" for c in columns
        }})
    return pd.DataFrame(rows)


def describe_split(features: Featurized, tr, va, te) -> None:
    """Where the acyclic molecules landed. They all share the empty scaffold, so
    they form one large group and the split sends them to train as a block -
    which is why the test set is entirely cyclic."""
    acyclic = {i for i, s in enumerate(features.scaffolds) if s == ""}
    print(f"[split] train={len(tr)} valid={len(va)} test={len(te)}")
    print(f"[split] acyclic molecules: {len(acyclic)} total, "
          + ", ".join(f"{n}={len(acyclic & set(ix))}"
                      for n, ix in (("train", tr), ("valid", va), ("test", te))))
    tiny = sum(1 for i in te if features.graphs[i].x.shape[0] <= 3)
    print(f"[split] test set: {len(te)} molecules, {tiny} with 3 atoms or fewer")

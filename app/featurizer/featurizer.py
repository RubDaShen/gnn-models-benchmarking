from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data

from app.config.config import Config


@dataclass
class Featurized:
    """Everything downstream needs, index-aligned across all four fields."""

    graphs: list[Data]
    fingerprints: np.ndarray
    targets: np.ndarray
    smiles: list[str]
    scaffolds: list[str]

    def __len__(self) -> int:
        return len(self.graphs)


def featurize_dataset(df: pd.DataFrame, cfg: Config) -> Featurized:
    """
    Featurize one molecule at a time.

    AqSolDB contains single-atom species and salts without covalent bonds. Doing
    this molecule by molecule means one failure discards one row instead of
    poisoning the batch.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg.morgan_radius, fpSize=cfg.morgan_bits
    )
    dc_featurizer = None
    if cfg.featurizer == "deepchem":
        from deepchem.feat import MolGraphConvFeaturizer

        dc_featurizer = MolGraphConvFeaturizer(use_edges=True)

    graphs: list[Data] = []
    fingerprints: list[np.ndarray] = []
    targets: list[float] = []
    kept_smiles: list[str] = []
    scaffolds: list[str] = []
    n_parse_errors = n_featurizer_errors = 0

    for smi, y in zip(df["smiles"], df["logS"].to_numpy(dtype=float)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            n_parse_errors += 1
            continue

        try:
            if dc_featurizer is not None:
                featurized = dc_featurizer.featurize([smi])
                if len(featurized) == 0 or not hasattr(featurized[0], "to_pyg_graph"):
                    raise ValueError("featurizer returned nothing")
                graph = featurized[0].to_pyg_graph()
                graph.x = graph.x.float()
            else:
                graph = _mol_to_pyg_native(smi)
                if graph is None:
                    raise ValueError("invalid molecule")
        except Exception:
            n_featurizer_errors += 1
            continue

        fp = generator.GetFingerprint(mol)
        arr = np.zeros((cfg.morgan_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)

        graph.y = torch.tensor([[float(y)]], dtype=torch.float)  # raw logS
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaffold = ""  # acyclic: no Bemis-Murcko scaffold

        graphs.append(graph)
        fingerprints.append(arr)
        targets.append(float(y))
        kept_smiles.append(smi)
        scaffolds.append(scaffold)

    print(
        f"[featurizer={cfg.featurizer}] kept {len(graphs)} molecules "
        f"(discarded: parse={n_parse_errors}, featurizer={n_featurizer_errors})"
    )
    return Featurized(graphs, np.array(fingerprints), np.array(targets),
                      kept_smiles, scaffolds)


_HYBRIDIZATIONS = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
}
_ELEMENTS = (1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53)  # H B C N O F P S Cl Br I


def _atom_features_native(atom) -> list[float]:
    """Per-atom feature vector for the fallback RDKit featurizer."""
    z = atom.GetAtomicNum()
    feats = [float(z == e) for e in _ELEMENTS] + [float(z not in _ELEMENTS)]
    feats += [
        atom.GetDegree() / 4.0,
        float(atom.GetFormalCharge()),
        atom.GetTotalNumHs() / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
    ]
    hyb = [0.0] * 5
    if atom.GetHybridization() in _HYBRIDIZATIONS:
        hyb[_HYBRIDIZATIONS[atom.GetHybridization()]] = 1.0
    return feats + hyb


def _mol_to_pyg_native(smiles: str) -> Data | None:
    """Build a PyG graph straight from RDKit, without DeepChem."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([_atom_features_native(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]  # undirected: both directions
    edge_index = (
        torch.tensor([src, dst], dtype=torch.long)
        if src else torch.empty((2, 0), dtype=torch.long)  # single-atom species
    )
    return Data(x=x, edge_index=edge_index)

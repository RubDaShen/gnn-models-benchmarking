# ChemiTech — GNN benchmark for aqueous solubility

Benchmark of three graph neural network architectures (GCN, GAT, GraphSAGE) against
a Random Forest over Morgan fingerprints, for predicting aqueous solubility (logS)
from molecular structure.

This is the code and the published results behind:

> *Graph Neural Networks for Molecular Property Prediction in a 3D Mobile
> Application for Learning Atomic Interactions.* CIIS 2026 — 9th International
> Conference on Systems Engineering.

The benchmark exists to answer one engineering question: which architecture can
serve a molecule the student has just built, accurately enough to be worth showing
and fast enough to feel immediate.

---

## Results

Mean ± standard deviation over five seeds, on a Bemis-Murcko scaffold split of
AqSolDB. Lower RMSE is more accurate; lower inference time is more viable in real
time.

| Model | RMSE (logS) | MAE | R² | Train (s) | Inference (ms/molecule) |
|---|---|---|---|---|---|
| GCN | 1.705 ± 0.050 | 1.320 ± 0.036 | 0.417 ± 0.034 | 28.8 ± 6.7 | 1.116 ± 0.029 |
| GAT | 1.604 ± 0.027 | 1.242 ± 0.028 | 0.485 ± 0.017 | 53.7 ± 8.9 | 1.395 ± 0.063 |
| **GraphSAGE** | **1.592 ± 0.030** | **1.242 ± 0.026** | **0.492 ± 0.019** | 56.5 ± 19.8 | **0.919 ± 0.007** |
| RF (baseline) | 1.947 ± 0.003 | 1.449 ± 0.003 | 0.241 ± 0.002 | 16.5 ± 0.3 | 68.844 ± 1.142 |

GraphSAGE was selected: lowest error and lowest latency, and roughly 3,600× smaller
than the forest (55.4 KiB against 194 MB serialized).

Two caveats worth reading before reusing these numbers:

- **The differences between the GNNs are small.** GraphSAGE versus GAT is not
  distinguishable (p = 0.67). GraphSAGE versus GCN gives p = 0.033, which does not
  survive Holm correction over the five pairwise comparisons (adjusted p = 0.066).
  The gap against the Random Forest is the only unambiguous one.
- **Error is not uniform.** Regressing predicted on observed solubility gives a
  slope of 0.50 against the identity — the model compresses the range. On molecules
  of ten atoms or fewer it predicts on average 1.08 log units too insoluble. See
  `predicciones_test.csv` if you want to check this yourself.

---

## Reproducing

```bash
git clone https://github.com/RubDaShen/gnn-models-benchmarking.git
cd gnn-models-benchmarking
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py --smoke      # ~1 minute, checks the pipeline end to end
python main.py              # full run, roughly 30-45 minutes on CPU
```

The dataset is not redistributed here. Download the curated AqSolDB release and save
it as `dataset/AqSolDB_v1.0_min.csv`:

> Sorkun, M.C., Khetan, A. & Er, S. AqSolDB, a curated reference set of aqueous
> solubility and 2D descriptors for a diverse set of compounds. *Scientific Data* 6,
> 143 (2019). https://doi.org/10.1038/s41597-019-0151-1

Only two columns are needed, `SMILES` and `Solubility`; the loader finds them under
several common names.

### What reproduces, and what does not

**Accuracy reproduces exactly.** The scaffold split is deterministic and every seed
is fixed, so RMSE, MAE and R² come out identical to three decimals given the same
library versions. We re-ran the whole benchmark months after the original run and
every accuracy figure matched.

**Timings do not.** They depend on the CPU, the thread count and system load. In our
own re-run the accuracy was identical while the latencies moved by a factor of 1.5
to 2.6. If you need to compare against the published figures, match the environment:

| | |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.12.1 (CPU build) |
| PyTorch Geometric | 2.8.0 |
| RDKit | 2026.03.3 |
| DeepChem | 2.8.0 |
| scikit-learn | 1.9.0 |
| GPU | none available to the process |
| Torch threads | 24 |

At batch size 1 the latency figures are dominated by framework dispatch overhead
rather than arithmetic. The script prints three reference points for the Random
Forest — `n_jobs=-1` one at a time, `n_jobs=1` one at a time, and the whole test set
in a single call — and the third is about 740× faster than the first. Read the
headline numbers as per-request cost in a single-molecule service, not as the cost
of the arithmetic.

---

## Outputs

Written to `resultados_benchmark/`. The versions behind the paper are committed in
this repository so you can inspect them without running anything.

| File | Contents |
|---|---|
| `entorno.csv` | library versions, CUDA availability, thread count |
| `resultados_crudos.csv` | one row per (model, seed) with all five metrics |
| `resultados_resumen.csv` | mean ± sd per model — the table above |
| `predicciones_test.csv` | one row per (model, seed, test molecule): SMILES, atom count, whether it is acyclic, observed, predicted, residual |

Column names and filenames are frozen: they are the published schema. `main.py` will
not rename them.

---

## How the benchmark is set up

**Split.** Bemis-Murcko scaffold, 80/10/10, groups assigned largest first. No
scaffold appears in two splits, so the test set is made of ring systems the model
never saw. This is harder than a random split and it has a consequence worth
knowing: all 2,791 acyclic molecules share the empty scaffold, form a single group,
and land in train as a block. **The test set is therefore 100% cyclic.**

**Fair comparison.** The three GNNs share an identical architecture (two
convolutions, batch norm, mean pooling, linear head), identical hyperparameters and
an identical training schedule. Only the convolution operator changes.

**Same measurement boundary.** Inference is timed with the molecule already
featurized, for every model. Featurization is measured separately and reported on
its own, so the two pipelines can be compared end to end without one of them
carrying preprocessing the other does not.

**Validation split.** Used only to select the stopping epoch for the GNNs. The
forest gets no validation-based selection, following standard practice, so both fit
their parameters on the same 80%.

### Configuration

Every hyperparameter lives in the `Config` dataclass at the top of `main.py`. The
defaults are the published values; changing them invalidates the comparison with the
table above.

```
--smoke                 250 molecules, 1 seed, 8 epochs (pipeline check only)
--dataset PATH          path to the AqSolDB CSV
--featurizer {deepchem,native}   deepchem reproduces the published numbers
--outdir PATH           where to write the CSVs
--threads N             torch CPU threads; latency depends strongly on this
```

---

## Citing

If you use this code or these results, please cite the paper. See `CITATION.cff`.

## License

The code in this repository is released under the MIT License — see `LICENSE`.

Two things the license does **not** cover:

- **The dataset.** AqSolDB is distributed by its own authors under their own terms
  and is not redistributed here. The result files under `resultados_benchmark/`
  contain SMILES strings derived from it, and are shared on the same attribution
  basis; cite Sorkun et al. (2019) if you reuse them.
- **The paper.** Copyright in the CIIS 2026 article is governed by the ACM
  publication agreement, not by this license.
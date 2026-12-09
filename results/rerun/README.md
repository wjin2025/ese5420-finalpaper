# From-scratch rerun (9 December 2026)

Jin Wang reran `notebooks/colab_notebook.ipynb` from an empty output folder to check that the paper's numbers
reproduce. Only `PROJECT_DIR` was changed, and two cells were added: one records the environment (start of the
notebook) and one compares the rerun with the exported results in `results/paper/` (end of the notebook).
Simulation stayed off (`RUN_SIMULATION = False`), as in the reference run.

**Machine.** Colab Pro, High-RAM CPU runtime: 8 CPU cores (PyTorch 4 threads), Python 3.13.18, numpy 2.4.6,
pandas 2.2.3, scikit-learn 1.6.1, scipy 1.16.3, lightgbm 4.6.0, torch 2.14.1+cpu.
Started 8 Dec 21:43 ET, finished 9 Dec 01:25 ET (about 3 h 40 min).

**Result** (`rerun_comparison.csv`; differences are absolute, against reference values rounded to 5 decimals,
so anything at or below 0.00001 counts as identical):

| | Main results | Model selection | Robustness reruns | 2024-2026 final check |
|---|---|---|---|---|
| LightGBM | identical | identical | identical | identical |
| Logistic regression | max 0.00006 | identical | max 0.00055 (mean 0.00001) | identical |
| MLP | max 0.00088 | max 0.00098 | max 0.00114 | max 0.00066 |

Every hyperparameter pick is the same and no row is missing. The MLP differences come from multithreaded PyTorch
training; they move reported MLP means by at most 0.0005 (e.g. shuffled overstatement 0.0165 -> 0.0166, final-check
shuffled error 0.0174 -> 0.0179). No conclusion of the paper changes.

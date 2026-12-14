# How Much Does Shuffled Cross-Validation Overstate Next-Day Stock Prediction?

Code and results for the ESE 5420 (University of Pennsylvania, Fall 2026) final paper of Group 5420:
Jin Wang, Qidi An, Yixun Lu. This is a course project written in the format of a machine learning paper; it has not been peer reviewed.

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (final version, December 2026). **Five-minute video:** https://youtu.be/WOy8z1x9BiA

**Question.** When predicting whether a NASDAQ-100 stock closes higher the next trading day, how much does shuffled
$K$-fold cross-validation overstate out-of-sample AUC compared with date-grouped and walk-forward validation, and does
that bias change which model is selected?

**Short answer.** The signal is weak: realized AUCs average only 0.514 to 0.518. Over 12 annual test years (2012-2023),
shuffled CV overstates the realized AUC in every year for logistic regression, LightGBM and a two-layer MLP, by 0.012 to
0.024 on average, roughly the size of the whole signal; walk-forward's mean error is at most 0.0035. The gap between
shuffled and date-grouped CV, which differ only in whether a day's stocks can share a fold, is 31-55% of the
overstatement (an accounting split between these schemes, not a causal decomposition); most of the rest disappears when
date-grouped folds validate only recent years. In a simulated panel with a known AUC, a common daily shock alone produces
such an overstatement, and it vanishes without one. The schemes often pick different hyperparameters, but the picks
perform about equally well. A single sealed 2024-2026 period, opened once, agrees in direction; its wide intervals cannot
fix the size of the bias. The 12 test years share most of their development data, so they are described, not tested.

---

## Where the paper's numbers come from

```
Kaggle price file (not redistributed, see "Data")
   │
   ▼
notebooks/colab_notebook.ipynb      the group's Colab notebook, Parts 1-13 (all real-data experiments)
   │  Step 21 exports the per-year numbers
   ▼
results/paper/*.csv                 results.csv, selection.csv, robust.csv, final.csv, splits.csv, ...
   │                                                     sim/run_sim.py ──► sim/sim_results.csv (simulated panel)
   ▼                                                                │
paper/analysis.py, paper/fig_design.py  ◄──────────────────────────────┘
   │
   ▼
every table, figure and number in the paper
```

| Path | What it is |
|---|---|
| `notebooks/colab_notebook.ipynb` | The notebook behind every real-data result: data checks, 23 features, look-ahead test, splits, the three validation schemes, logistic regression, LightGBM, MLP, model selection, robustness reruns, the 2024-2026 final check, and the export. Live copy: <https://colab.research.google.com/drive/1PRNnM-LmKXILUlrXRlhSEvTBvLgdDDUv> |
| `results/paper/` | The notebook's exported results, exactly as used in the paper |
| `results/rerun/` | A from-scratch rerun of the notebook on another machine and its row-by-row comparison with `results/paper/` |
| `sim/` | The simulated panel with a known AUC: `simpanel.py` (model), `run_sim.py` (runs the replications), `sim_results.csv` (the 400 replications used in the paper). Same code as Part 12 of the notebook |
| `paper/` | The submitted paper (`paper.pdf`) and the scripts that turn the CSVs into the paper's tables (`tab_*.tex`), numbers (`numbers.tex`) and figures (`fig_*.pdf`) |
| `src/`, `tests/`, `analysis.ipynb` | An independent local implementation of steps 1-6 (data, features, splits, models, logistic-regression bias analysis), with 61 automated checks (look-ahead test, split checks, AUC code against scikit-learn). It reproduces the notebook's 36 logistic-regression results to within 0.00002 on a different machine |
| `docs/` | The approved project proposal; `docs/internal/` holds the team's working notes (progress log, instructions for the coding assistant) |
| `figures/` | Early version of the key figure (checkpoint, 9 Nov) |

## Reproducing the results

1. **Data.** Download `NASDAQ100_Historical_Data.csv` from
   [Kaggle](https://www.kaggle.com/datasets/jacksaleeby/nasdaq100-historical-data-2000-2026-upvote).
2. **Real-data experiments.** Open the notebook in Colab, set `PROJECT_DIR` (section 1.2) to an **empty** Drive folder that
   contains the CSV, and run all cells. Results are checkpointed to `PROJECT_DIR/outputs` after every test year, so a
   stopped run resumes; an existing `outputs` folder is read instead of retrained, so a true rerun needs an empty folder.
   The slowest steps are the LightGBM and MLP model-selection analyses.
3. **Simulated panel.** `python sim/run_sim.py sim_results.csv` (about 2.5 hours on two CPUs; resumable). It is switched off
   in the notebook (`RUN_SIMULATION = False`) for speed.
4. **Paper tables and figures.** `cd paper && NOPENNY=9.9 python analysis.py && python fig_design.py`.
   Running this on the files in `results/paper/` and `sim/` reproduces the paper's tables and numbers exactly.

Requirements: Python 3.11 with numpy, pandas, scipy, scikit-learn, lightgbm, matplotlib, torch (notebook only) and
pandas_market_calendars (`fig_design.py` only). The local environment is pinned in `requirements.txt`.

**Determinism and a from-scratch rerun.** All randomness uses seed 5420, and every model and validation scheme uses the
same folds and the same 1,000 day-bootstrap resamples. In the notebook, LightGBM is trained multithreaded (`n_jobs=-1`)
and the MLP uses PyTorch on the CPU. A from-scratch rerun on a different Colab machine (8 CPUs, newer library versions)
reproduced every LightGBM number exactly and every logistic-regression number to within 0.0006, with every
hyperparameter pick the same; MLP numbers differed by at most 0.0011 per entry (0.0005 in any reported mean). No
conclusion changes. Details: [`results/rerun/`](results/rerun/). The simulated panel runs LightGBM in deterministic mode.

**A note on intervals.** Some notebook cells (Steps 9-19) also print 95% t-intervals and sign-test p-values across the 12
test years. The 12 development sets are nested, so those intervals treat dependent years as independent and are
superseded: the paper describes the 12 years (mean, range, counts) without intervals. The simulated panel's 95% intervals
describe the simulation only, not the real years. The notebook marks these cells with a note.

## Data

*NASDAQ-100 Historical Data 2000-2026* by jacksaleeby on Kaggle, licensed CC BY-SA 4.0 (upstream price source not named).
514,075 rows, 100 tickers, 3 January 2000 to 18 February 2026. The price data are not included in this repository; only
derived results (AUCs) are. Feature definitions follow the Kaggle competition
"Stock Market Signal: Predict Next-Day Returns" (23 of its 27 indicators; the other 4 are exact rescalings of returns).

## AI use

See the AI use statement in the acknowledgements of the paper.

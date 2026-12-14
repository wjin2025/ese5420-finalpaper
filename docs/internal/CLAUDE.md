# Group 5420 final paper: how much does shuffled CV overstate next-day stock AUC?

Read docs/proposal.txt first. It is the approved plan. Do not change the design without asking Jin.
Talk to Jin in Chinese, explain every step plainly, and keep code readable (Jin must explain every line).

## Environment
conda env `finalpaper`, Python 3.11; pandas 3.1, numpy 2.4, scikit-learn 1.9, lightgbm 4.7 (see requirements.txt). Mac M1 Pro. LightGBM uses n_jobs=-1 plus deterministic=True, force_row_wise=True.

## Data
data/NASDAQ100_Historical_Data.csv: Ticker, Date, Open, High, Low, Close, Adj Close, Volume; 100 tickers, 2000-01-03 to 2026-02-18.

## Features
The 27 indicators documented by the Kaggle competition "Stock Market Signal: Predict Next-Day Returns"
(https://www.kaggle.com/competitions/stock-market-signal-predict-next-day-returns): return_1d/5d/10d/20d,
sma_ratio_5/10/20/50/200, ema_ratio_12/26, macd_hist, rsi_14, bb_position, volatility_10d/20d/60d,
volume_sma_ratio_10/20, daily_range, avg_range_10d, high_low_ratio, momentum_10d/20d, roc_5, roc_10, atr_14.
We only borrow the definitions; our prices are the NASDAQ-100 CSV above. Implementation: make_features in src/step2_features.py.
We use 23 of the 27: momentum_10d, momentum_20d, roc_5, roc_10 are exact rescalings of return_10d/20d/5d/10d and are
dropped (decided by Jin + Qidi; state this in the paper and to the professor). Model table: 491,772 rows, 50.58% up.
Look-ahead test: tests/test_step2_no_lookahead.py. Rerun python -m pytest after ANY change to src/step2_features.py.

## Team workflow
Each part has an owner (see proposal "Who does what"); the others review it. Qidi owns features and splits;
Jin owns models; Yixun owns error analysis, bootstrap, key figure. Help Jin review others' code, do not silently rewrite it.
Qidi works in Colab; the group adopted Qidi's Colab version as the reference. When porting Colab code into src/, keep the logic
unchanged, then verify the port reproduces Qidi's numbers exactly.

## Rules (never break)
- Features at day t use only data up to day t, computed per ticker (groupby Ticker). No center=True, no shift(-1) in features.
- Label = 1 if next-day Adj Close is higher (shift(-1) within ticker); drop each ticker's last day. Secondary label for robustness: beats the day's cross-sectional median return.
- 200-day warm-up dropped per ticker.
- Every step learned from data (clipping, scaling, tuning) goes inside the folds: use sklearn Pipeline.
- For test year Y: dev = 2000..Y-1, test = Y. Purge the last dev day before refitting on the full dev set.
- Three schemes on the dev set:
  1. shuffled 5-fold over rows;
  2. date-grouped 5-fold with dates assigned to folds AT RANDOM (not contiguous blocks), so a day's stocks share a fold;
  3. expanding-window walk-forward over the last 5 dev years (one fold per year), purging the last training day.
- Scheme estimate (cv_auc) = mean of the 5 fold AUCs (same rule for all schemes).
- True AUC in year Y gets a day-bootstrap 95% interval: resample trading days with replacement, 1,000 times.
- Estimation error = estimate - true AUC. Measured with FIXED default configs, not the tuned best.
- The 2024-01 to 2026-02 test is used ONCE at the very end, after every choice. Never touch it otherwise.
- SEED = 5420 everywhere (Qidi's choice, adopted 2026-11-07). Results go to results/results.csv (model, year, scheme, cv_auc, test_auc, test_lo, test_hi; error = cv_auc - test_auc), saved after every year so runs can resume.

## Fixed configs (src/config.py; Qidi's frozen configuration, adopted by the group 2026-11-07)
- Logistic regression: Clip each feature to its 1st-99th percentile (fit on the training fold) -> StandardScaler -> L2 LogisticRegression. Fixed C = 1 (bias analysis); grid C in {0.001, 0.01, 0.1, 1, 10} (selection analysis).
- LightGBM: n_estimators=300, learning_rate=0.05, min_child_samples=200, subsample=0.8 (freq 1), colsample_bytree=0.8, random_state=SEED. Fixed num_leaves = 32; grid num_leaves in {8, 16, 32, 64, 128}.
- Code: src/step4_models.py, src/step5_evaluate.py (cv_auc, test_auc, run_years), src/step6_summary.py (summary + key figure).

## Order of work
LR bias analysis -> LightGBM -> model-selection analysis -> robustness reruns (no prices < $5; median label) -> final 2024-26 check -> MLP (optional) -> simulated panel (optional).

## Layout
Files are numbered by pipeline step: src/step1_load_data.py -> step2_features -> step3_splits -> step4_models ->
step5_evaluate -> step6_summary; settings in src/config.py; tests/test_stepN_*.py check step N. analysis.ipynb is the
main notebook (sections = steps 1-6). docs/ = proposal; notebooks/colab_notebook.ipynb = archive of the group Colab
(the link submitted to the professor); notebooks/early_draft.ipynb = old draft. data/ is not committed.
README.md is the guided tour; docs/internal/PROGRESS.md the status (this file now lives in docs/internal/). Keep this structure when adding files.
Paper pipeline (added 2026-12-08): notebooks/colab_notebook.ipynb (Qidi's final Colab, Parts 1-13, the reference for every
paper number) exports results/paper/*.csv; sim/ holds the simulated panel (simpanel.py, run_sim.py, sim_results.csv);
paper/analysis.py + paper/fig_design.py turn those files into the paper's tables, numbers and figures (generated files are
not committed). In the Colab reference, LightGBM runs with n_jobs=-1 and no deterministic flag (decision 2026-12-08: keep it,
and report the rerun difference in the paper).

## Attribution
Work so far (data, features, splits, models, evaluation) is credited to "Jin and Qidi" jointly; do NOT write
"Qidi wrote it, Jin reviewed". Yixun: key figure refinement, error analysis, bootstrap review.

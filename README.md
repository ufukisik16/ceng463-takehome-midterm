# CENG 463 – Machine Learning, Take-Home Midterm (Fall 2026–27)

Reproducible code for all five questions.

* **Classification (Q1, Q2, Q4, Q5):** UCI Bank Marketing (`bank-additional-full`), binary target `y`
  (term deposit subscribed). `duration` is excluded from all models (post-outcome information) and used
  only in the explicit leakage demonstration.
* **Regression (Q3):** California Housing (1990 census), target `median_house_value`.

See `data/SOURCES.md` for provenance and checksums.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce

Run from the project root (the folder containing `src/`):

```bash
python -m src.env_info          # writes results/environment.txt
python -m src.q1_data_prep      # Q1: audit, fixed split (data/splits/bank_splits.json), leakage demo
python -m src.q2_classification # Q2: LR / NB / k-NN / dummy, tuning, imbalance, error analysis
python -m src.q3_regression     # Q3: housing split, OLS/Ridge/Lasso/tree/RF, curves, regularization, residuals (~10 min)
python -m src.q4_trees_ensembles # Q4: tree / RF / AdaBoost / GB vs Categorical NB, sweeps, importance (~25 min on 2 cores)
python -m src.q5_model_selection  # Q5 a-d: CV, noise robustness, paired bootstrap, multi-criteria (~3 min); writes results/q5_frozen.json
# python -m src.q5_model_selection --final-test   # Q5e: ONE-TIME test evaluation (only after CONFIRMED=True in src/q5_criteria.py)
python -m src.report_tables       # compact report tables -> results/report_tables/ (used by report/main.tex)
```

Or simply: `bash run_all.sh`.

Report: `cd report && latexmk -pdf main.tex` (LaTeX skeleton; tables from `results/report_tables/`, figures from `results/figures/`).

Submission archive: `python -m src.package_submission --id <StudentID>` → `dist/CENG463_Midterm_<StudentID>.zip`
(`--check` runs the completeness checks only; `--strict` refuses to build if a check fails).

## Protocol

* One global seed (`SEED = 42` in `src/config.py`) for splitting, CV shuffling and models.
* Exact duplicates removed **before** splitting; then a stratified 60/20/20 train/validation/test split,
  saved to `data/splits/bank_splits.json` and reused by every later script.
* All imputation, scaling, encoding and feature selection live inside sklearn `Pipeline`s, so they are
  fitted on training data only (or on the training folds inside cross-validation).
* Hyper-parameters are chosen by 5-fold stratified CV on the training partition and/or the validation
  partition. The test partition is used once, in Q5, after all configurations are frozen.

## Layout

```
data/raw/           raw CSV files
data/splits/        saved partition indices
src/                config, data loading, preprocessing, one script per question
results/tables/     every table as .csv and .tex
results/figures/    every figure as .pdf (for LaTeX) and .png
report/             LaTeX report
```

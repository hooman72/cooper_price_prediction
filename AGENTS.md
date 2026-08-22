# AGENTS.md — guidance for AI agents working on this repo

## Project goal

Predict copper futures prices from historical copper data, the USD/IRR exchange rate,
and a fixed-income (risk-free rate) series. This is a university final project, so every
step must be kept — no throwaway code. Each step should be a committed, documented
script or notebook.

## Conventions

- **Language**: keep all code comments, docstrings, and written documentation in English.
  The user communicates in English; respond in English.
- **Python**: 3.14. Use `from __future__ import annotations` at the top of modules.
- **Data access**: always read from `data/copper_market.db` (the SQLite database), not
  directly from the raw CSV/XLSX files, unless you are rebuilding the database.
- **No temporary code**: do not create scratch files. Write real scripts under `src/`
  or `scripts/` with clear names and docstrings. Keep everything — this is a graded
  project and the process matters as much as the result.
- **Idempotency**: ingestion / build scripts must be safe to re-run. They should replace
  their outputs, not append indefinitely.
- **Commit messages**: imperative mood, e.g. "Add feature engineering for copper lags".

## Current state

- Step 1 complete: `src/build_database.py` builds `data/copper_market.db` with three
  tables (`copper_futures`, `usd_irr`, `fixed_income`). See README for the merge logic.
- Step 2 complete: `src/clean_data.py` builds `*_clean` tables for each source table
  (originals untouched). Anomalies are detected with four interpretable rules
  (R1 decimal-point/ridiculous values, R2 impossible precision, R3 change_pct
  mismatch, R4 broken OHLC structure) -- NOT statistical outlier models, because
  the professor's corruptions are deliberate and obvious. Missing data is imputed
  only after corruption is fixed: copper volume via IterativeImputer, usd persian_date
  via the Jalali calendar (jdatetime, reproduces all 13,398 known values exactly).
  The clean tables key on `date` (no `id` column). Findings and rationale:
  `docs/data_quality_audit.md`.
- Step 2 supplement complete: `src/date_gap_analysis.py` verifies there are no
  *missing dates* in copper or fixed income. USD/IRR is made gapless: every
  missing calendar day (Fridays, pre-2009 Thursdays, Iranian holidays) is
  inserted into `usd_irr_clean` with the price linearly interpolated in equal
  steps between the surrounding observed prices, rounded to whole rials, and
  flagged `missing_day` (**3,126 inserted rows**, total `usd_irr_clean` 16,845).
- Step 4a complete: `src/predict_kronos.py` forecasts copper with
  `NeoQuasar/Kronos-base` (vendored `external/Kronos`). Backtest on 3 rolling
  origins with MAE/RMSE/MAPE/DirAcc vs a naive baseline (table
  `kronos_backtest`), plus a live 30-day forecast (table `kronos_forecast`,
  chart `outputs/kronos_live_forecast.png`). Plain Kronos **loses to naive**
  (MAE 1.05 vs 0.30) -- daily bars are outside its 5-min-dominant training data.
- Step 4b complete: `src/predict_kronos_exog.py` blends the fixed-income
  series via a RidgeCV residual correction on Kronos' 30-day drift (the
  tokenizer's fixed OHLCV+amount input cannot take exogenous channels without
  retraining). The blend **beats both** Kronos and naive (MAE 0.27 / RMSE 0.31
  / MAPE 4.3%). Tables `kronos_fi_backtest`, `kronos_fi_forecast`; chart
  `outputs/kronos_fi_live_forecast.png`. Full write-up:
  `docs/kronos_forecasting.md`. Shared helpers: `src/kronos_utils.py`.
- Step 2e (EDA) complete: `src/eda.py` produces nine exploratory charts
  (`outputs/eda_*.png`) and `docs/eda_findings.md` narrates them. Key finding:
  a -22.05% single-day move on 2025-07-31 is internally consistent (no
  cleaning rule fired) but beyond any COMEX limit -- flagged as a probable
  undetected corruption.
- Step 3 complete: `src/features.py` + `src/feature_engineering.py` build the
  13-feature modeling matrix (daily/weekly return, SMA distances, weekly
  volatility, multi-day deltas, fixed-income + USD/IRR macro) stored in table
  `modeling_features`. Models predict next-day **return** (target_1d), not
  absolute price -- prevents linear-model divergence in recursive rollouts.
- Step 4c complete: `src/predict_baselines.py` trains LinearRegression
  (StandardScaler pipeline), RandomForest, XGBoost, LightGBM on those
  features with the same 3-origin/30-day protocol as Kronos; recursive
  rollout recomputes price features per step, forward-fills macro features.
  Tables `baselines_backtest`, `baseline_forecast_<model>`,
  `baselines_importance`. **XGBoost best overall (MAE 0.209, beats all
  Kronos variants and naive)**.
- Step 5 complete: `src/visualize_results.py` renders six comparison charts
  (metric bars, forecast paths, per-origin MAE, directional accuracy,
  feature importance, correlation heatmap) into `outputs/`. `results.md` at
  the repo root is the **analysis-only report** (no implementation details).
- Step 4d complete: `src/predict_ensemble.py` aggregates all six models
  (inverse-RMSE weighting) with a confidence score from model agreement,
  producing point + 80%/95% interval forecasts at 1/7/14/30 trading days.
  Tables `ensemble_backtest`, `ensemble_forecast`; charts
  `outputs/ensemble_live_forecast.png`, `outputs/ensemble_horizon_summary.png`.
  **Best directional accuracy in the study (62.1%)** at MAE 0.268.
- Step 6 complete: `docs/managerial_interpretation.md` answers the brief's
  four managerial questions; `docs/final_report.md` is the 4-page assembled
  report (goal, data, EDA, models, interpretation, next steps). Both are
  converted to PDF by `scripts/build_report_pdfs.py` (ReportLab).
  `scripts/make_notebook.py` generates and executes
  `notebooks/copper_analysis.ipynb` (the brief's required notebook).
  Public repo: https://github.com/hooman72/cooper_price_prediction

## Key data notes (important for future steps)

- Use the `*_clean` tables for modeling; they carry `is_modified`,
  `modification_reason` and `original_<field>` audit columns.
- The three series have **different date coverage** and different frequencies:
  - Copper: trading days only (no weekends/holidays), 2001-01-02 -> 2026-07-31.
    Its 36 Sunday rows are genuine thin-volume Globex sessions (real data).
  - USD/IRR: `usd_irr_clean` is **gapless daily** 1980-03-22 -> 2026-05-04
    (16,845 rows); 3,126 inserted rows carry `modification_reason = 'missing_day'`.
  - Fixed income: calendar daily (weekly value forward-filled), 2001-03-27 -> 2026-05-05.
- A date join across all three tables yields ~4,583 overlapping trading days. Use a
  left join on copper dates when building the modeling table, and forward-fill macro
  features to the nearest prior value where needed.
- Copper `volume`/`change_pct` in the clean table are fully populated (no NULLs).
- USD `usd_price` is whole-rial only in the clean table; `persian_date` is fully populated.

## Environment

- Working dir: `C:/uni/BA/final project`
- Shell: Git Bash on Windows. Use forward slashes in paths inside Python.
- The `data/` folder holds both raw sources and the generated `.db` file. The `.db` is
  git-ignored (regenerable); raw sources are tracked.
- No virtual environment is currently in use; packages are installed globally.
- **Kronos steps (4a/4b) use a dedicated venv** `.venv` on Python 3.12, because
  the Kronos repo pins `pandas==2.2.2` / `matplotlib==3.9.3` (no 3.14 wheels).
  Frozen deps: `requirements-kronos.txt`. Kronos itself is vendored under
  `external/Kronos` (MIT) and imported via `sys.path`, not pip-installed. Model
  weights (`NeoQuasar/Kronos-base`, 102M params) cache in the HuggingFace user
  cache on first run. Run the Kronos scripts with `.venv/Scripts/python`.

## How to rebuild the database

```bash
python src/build_database.py
```

This deletes and recreates `data/copper_market.db` from the raw files in `data/`.

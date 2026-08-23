# Copper Price Prediction

University project for predicting copper futures prices using historical market data
and macroeconomic indicators.

**Repository**: https://github.com/hooman72/cooper_price_prediction (public -- this
repo IS the submission; code does not need to be sent separately).

## What to submit

| Deliverable | File |
|---|---|
| Complete notebook (executed, with explanations) | `notebooks/copper_analysis.ipynb` |
| Final report, 2-4 pages (PDF) | `docs/final_report.pdf` |
| Managerial interpretation (PDF) | `docs/managerial_interpretation.pdf` |
| Full results comparison (analysis only) | `results.md` |
| EDA charts + findings | `outputs/eda_*.png`, `docs/eda_findings.md` |
| Everything else (code, data lineage) | this repository (see the GitHub URL above) |

## Data sources

All raw files live under `data/`. They are ingested into a single SQLite database
(`data/copper_market.db`) by `src/build_database.py`.

| Raw file | Covers | Merged into table |
|---|---|---|
| `Copper Futures Historical Data2001to2020.csv` | 2001-01 → 2020-10 | `copper_futures` |
| `Copper Futures Historical Data2020to2026.csv` | 2020-01 → 2026-07 | `copper_futures` |
| `usd_price_2001to2025.xlsx` | 1980-03 → 2025-05 | `usd_irr` |
| `usd_price_2011to2026.xlsx` | 2011-11 → 2026-05 | `usd_irr` |
| `fixed_income_historical.csv` | 2001-03 → 2026-05 | `fixed_income` |
| `UNRATE.csv` | 1948-01 → 2026-07 | `fred_unrate` |
| `FEDFUNDS.csv` | 1954-07 → 2026-07 | `fred_fedfunds` |
| `CPIAUCSL.csv` | 1947-01 → 2026-07 | `fred_cpiaucsl` |
| `DTWEXBGS.csv` | 2006-01 → 2026-08 | `fred_dtwexbgs` |
| `INDPRO.csv` | 1919-01 → 2026-07 | `fred_indpro` |

The five `*.csv` files starting with `UNRATE` are fetched from the FRED API
by `src/fetch_fred_data.py` (requires a `fed_api_key` entry in `data/.env`).
They are tracked in git as raw sources, like the others.

### Merge strategy

- **Copper futures** — the two CSV files overlap exactly on Jan–Oct 2020 with identical
  prices, so they are concatenated and duplicate dates are dropped (last file wins).
- **USD/IRR** — the two files disagree by a small margin on shared dates
  (mean ~2,260 IRR) because they come from different sources. We trust
  `usd_price_2001to2025.xlsx` (which also carries the Persian calendar date) up to its
  last date, then append only the *extra* rows from `usd_price_2011to2026.xlsx` that
  extend past 2025-05-27. Those appended rows have `persian_date = NULL`.
- **Fixed income** — single clean file; loaded as-is.

### Database schema

```
copper_futures(date UNIQUE, price, open, high, low, volume, change_pct)
usd_irr      (date UNIQUE, persian_date, usd_price)
fixed_income (date UNIQUE, weekly_return)
```

`volume` is parsed from the `"14.63K"` format into a raw number (thousands → count).
`change_pct` is stored as a float with the `%` sign stripped. Missing volumes are
stored as `NULL`.

## Setup

Two environments:

- **Data pipeline (Steps 1-3)** -- system Python:
  ```bash
  pip install -r requirements.txt
  python src/build_database.py
  ```
  This (re)creates `data/copper_market.db`.

- **Kronos forecasting (Steps 4a/4b)** -- project venv (Python 3.12; the repo
  pins `pandas==2.2.2` / `matplotlib==3.9.3`, which have no 3.14 wheels):
  ```bash
  py -3.12 -m venv .venv
  .venv/Scripts/python -m pip install -r requirements-kronos.txt
  .venv/Scripts/python src/predict_kronos.py       # Step 4a
  .venv/Scripts/python src/predict_kronos_exog.py  # Step 4b
  ```
  Kronos itself is vendored under `external/Kronos` (MIT) and imported from
  there -- it is not pip-installed. Model weights (`NeoQuasar/Kronos-base`,
  102M params) download to the HuggingFace user cache on first run.

## Project layout

```
data/        raw source files + generated SQLite database
docs/        project brief and supporting documentation
external/    vendored third-party code (Kronos)
outputs/     forecast charts (generated)
results.md   comparison-and-analysis-only results report
scripts/     one-off analysis / utility scripts (future steps)
src/         main pipeline code (ingestion, features, models, ...)
requirements.txt        data-pipeline dependencies (system Python 3.14)
requirements-kronos.txt frozen venv for the modeling steps (Python 3.12)
README.md
AGENTS.md    guidance for AI agents working on this repo
```

## Roadmap

- [x] Step 1 — Build SQLite database from raw files, merge overlapping sources.
- [x] Step 2 — Data quality audit: detect anomalies (decimal-point, impossible
      precision, change_pct mismatch, broken OHLC) and impute missing data
      (copper volume, USD persian_date). Clean tables keep originals + flags.
- [x] Step 2s — Date-gap analysis; USD/IRR made gapless by interpolation.
- [x] Step 2e — EDA: nine charts + findings (`src/eda.py`, `docs/eda_findings.md`).
- [x] Step 3 — Feature engineering: daily/weekly return, moving averages,
      weekly volatility, multi-day changes + macro features (`modeling_features`).
- [x] Step 4a — Kronos-base forecasting + MAE/RMSE backtest vs naive baseline.
- [x] Step 4b — Fixed-income residual-correction blend on top of Kronos.
- [x] Step 4c — Classical ML (Linear Regression / Random Forest / XGBoost /
      LightGBM) on engineered features, same backtest protocol.
- [x] Step 4d — Ensemble of all 6 models (inverse-RMSE weighting) with
      confidence score, forecasting at 1/7/14/30 days.
- [x] Step 5 — Comparison visuals + `results.md` (analysis-only report).
- [x] Step 6 — EDA, managerial interpretation, final report (PDFs) +
      executed notebook.
- [x] Step 7 — Five FRED US-macro series (UNRATE, FEDFUNDS, CPIAUCSL,
      DTWEXBGS, INDPRO) fetched from the St. Louis Fed API and added to the
      database as `fred_*` tables (`src/fetch_fred_data.py`,
      `src/add_macro_tables.py`). Integrated into the copper-USD feature
      set (monthly series release-lag shifted to avoid look-ahead). A
      controlled comparison (`src/compare_feature_sets.py`) showed the FRED
      features carry no daily-frequency signal for copper beyond the
      price-derived features.
- [x] Step 8 — Three-leg prediction architecture for the rial price of
      copper: copper in USD (`src/features.py`, `src/predict_baselines.py`,
      `src/predict_ensemble.py`), USD/IRR (`src/features_usd.py`,
      `src/predict_usd.py`), and the combined copper-in-IRR product
      (`src/predict_copper_irr.py`). USD/IRR removed from the copper
      feature set (it is unrelated to the dollar price of copper and now
      has its own model). Visuals in `src/visualize_results.py`.
- [x] Step 9 — Data-driven feature engineering: candidate pools for both
      legs (technical indicators, longer horizons, lags, drawdown, OHLC
      structure) pruned by forward-then-backward greedy selection under
      walk-forward CV (`src/features_extended.py`,
      `src/features_usd_extended.py`). Copper: 18 → 16 features, CV MAE
      -3.85%. USD/IRR: 16 → 8 features, CV MAE -21.9% (directional
      accuracy up to 59.8%).

See `results.md` for the full model comparison across all three legs. The
best copper-USD point model is Random Forest (MAE 0.268 USD/lb); USD/IRR is
a random walk in levels (naive wins on point error) but up to 60%
directionally forecastable; the combined copper-in-IRR naive baseline wins
on point error but the optimized best pair cuts that gap by 14%. Managerial
interpretation and the 4-page final report are in `docs/` (both as `.md`
and `.pdf`); the executed notebook is `notebooks/copper_analysis.ipynb`.

## Tech stack

- Python 3.14 (data pipeline), 3.12 venv (modeling -- Kronos pins)
- pandas, numpy, scikit-learn, xgboost, lightgbm, torch (CPU), reportlab
- Kronos foundation model (vendored, MIT)
- SQLite (standard library `sqlite3`)
- git
# Copper Price Prediction

University project for predicting copper futures prices using historical market data
and macroeconomic indicators.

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

```bash
pip install -r requirements.txt
python src/build_database.py
```

This (re)creates `data/copper_market.db`.

## Project layout

```
data/        raw source files + generated SQLite database
docs/        project brief and supporting documentation
scripts/     one-off analysis / utility scripts (future steps)
src/         main pipeline code (ingestion, features, models, ...)
requirements.txt
README.md
AGENTS.md    guidance for AI agents working on this repo
```

## Roadmap

- [x] Step 1 — Build SQLite database from raw files, merge overlapping sources.
- [x] Step 2 — Data quality audit: detect anomalies (decimal-point, impossible
      precision, change_pct mismatch, broken OHLC) and impute missing data
      (copper volume, USD persian_date). Clean tables keep originals + flags.
- [ ] Step 3 — Feature engineering (lags, rolling stats, technical indicators).
- [ ] Step 4 — Model training and evaluation.
- [ ] Step 5 — Results, backtesting, and report.

## Tech stack

- Python 3.14
- pandas, numpy, scikit-learn, openpyxl, jdatetime
- SQLite (standard library `sqlite3`)
- git
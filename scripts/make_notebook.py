"""
make_notebook.py
================
Generate and execute the complete analysis notebook required by the project
brief ("Expected outputs" #1).

The notebook walks through every stage -- data preparation, EDA, feature
engineering, modeling, evaluation, managerial interpretation -- with markdown
explanations, reusing the committed pipeline modules under ``src/``. Kronos
inference (slow on CPU) is NOT re-run; its stored results are loaded from the
database instead.

Output: ``notebooks/copper_analysis.ipynb`` (executed, outputs embedded).

Run with::

    .venv/Scripts/python scripts/make_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Copper Price Prediction -- Complete Analysis

**Business Analytics -- Sharif University of Technology, Final Project**

This notebook walks through the full pipeline: data preparation, exploratory
data analysis, feature engineering, model building, evaluation, and
managerial interpretation. It reuses the committed modules in `src/` so the
notebook stays in sync with the reproducible scripts. The companion
repository (code + data lineage): https://github.com/hooman72/cooper_price_prediction

**Task**: predict the **rial price of copper** by decomposing it into three
legs -- copper in USD, the USD/IRR exchange rate, and their combined product
-- and evaluate each with interpretable metrics (MAE, RMSE, MAPE,
directional accuracy).
""")

md("""## 1. Data preparation

All data lives in `data/copper_market.db` (SQLite), built by
`src/build_database.py` from the raw files. Deliberate corruptions in the
raw sources were detected by four interpretable rules (decimal-point errors,
impossible precision, change_pct mismatch, broken OHLC) and repaired into
`*_clean` tables with full audit columns (`src/clean_data.py`). The USD/IRR
series was made gapless by inserting non-trading days with interpolated
prices (`src/date_gap_analysis.py`).
""")

code(
    """import sys
from pathlib import Path
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from kronos_utils import _connect, load_copper

copper = load_copper()
with _connect() as con:
    fi = pd.read_sql_query("SELECT date, weekly_return FROM fixed_income_clean ORDER BY date", con)
    usd = pd.read_sql_query("SELECT date, usd_price FROM usd_irr_clean ORDER BY date", con)

print(f"Copper:   {len(copper)} rows, {copper.index.min().date()} -> {copper.index.max().date()}, last close {copper['close'].iloc[-1]:.3f}")
print(f"USD/IRR:  {len(usd)} rows (gapless daily)")
print(f"Fixed inc:{len(fi)} rows")
copper.tail(3)"""
)

md("""### Corruption audit trail

The clean tables keep `is_modified` and `modification_reason` flags -- every
repaired value can be traced back to its original.
""")

code(
    """with _connect() as con:
    mods = pd.read_sql_query(
        "SELECT modification_reason, COUNT(*) AS n FROM copper_futures_clean "
        "WHERE is_modified = 1 GROUP BY modification_reason", con)
mods"""
)

md("""## 2. Exploratory data analysis

Full EDA lives in `src/eda.py` (nine charts in `outputs/eda_*.png`,
narrative in `docs/eda_findings.md`). The key views:""")

code(
    """fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax1.plot(copper.index, copper['close'], lw=0.9, color='steelblue')
ax1.set_title('Copper close price, 2001-2026')
ax1.set_ylabel('USD/lb')
ax2.bar(copper.index, copper['volume'] / 1e3, width=1.5, color='indianred')
ax2.set_title('Volume (thousands)')
ax2.set_ylabel('K')
plt.tight_layout()
plt.show()"""
)

code(
    """ret = copper['close'].pct_change().dropna()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.plot(ret.index, ret * 100, lw=0.5, color='teal')
ax1.set_title('Daily returns (%)')
ax2.hist(ret * 100, bins=120, color='teal', edgecolor='white', lw=0.2)
ax2.set_title(f'Return distribution: skew {ret.skew():.2f}, excess kurtosis {ret.kurt():.1f}')
plt.tight_layout()
plt.show()

print(f"mean {ret.mean()*100:.4f}% | std {ret.std()*100:.3f}% | annualised vol {ret.std()*np.sqrt(252)*100:.1f}%")
print(f"days beyond +/-5%: {(ret.abs() > 0.05).sum()} ({(ret.abs() > 0.05).mean()*100:.1f}%)")"""
)

md("""**Key EDA findings** (details in `docs/eda_findings.md`):

- Long upward trend 0.7 -> 6.4 USD/lb with regime shifts (2008 GFC collapse,
  2011-2020 sideways, sharp post-2021 rally).
- Fat-tailed daily returns (excess kurtosis ~8.5), mild negative skew.
- Volatility clusters at the 2008 GFC, 2020 COVID and 2022 war spikes.
- **Special point**: a -22.05% single-day fall on 2025-07-31 exists in the
  raw data, is internally consistent (so no cleaning rule fired) but exceeds
  any COMEX daily limit -- flagged as a probable undetected corruption.
- Contemporaneous correlation of copper returns with both macro series is
  ~zero; only multi-day macro momentum carries signal.
""")

md("""## 3. Feature engineering

`src/features.py` builds the five required families -- daily return, weekly
return, moving averages, weekly volatility, multi-day changes -- plus macro
momentum features. 13 features total, stored in `modeling_features`.""")

code(
    """from features import FEATURE_COLS, FEATURE_GROUPS, TARGET_COL, build_features

fdf = build_features()
for group, cols in FEATURE_GROUPS.items():
    print(f"{group:<20} {', '.join(cols)}")
print(f"\\nrows: {len(fdf)}, complete rows: {fdf[FEATURE_COLS].notna().all(axis=1).sum()}")"""
)

code(
    """fdf[['ret_1d', 'ret_5d', 'ma_20d_dist', 'vol_5d', 'fi_ret_5d']].describe().round(4)"""
)

md("""## 4. Models

Seven variants were evaluated on identical 30-trading-day horizons from three
rolling origins (`src/predict_kronos.py`, `src/predict_kronos_exog.py`,
`src/predict_baselines.py`): Linear Regression, Random Forest, XGBoost,
LightGBM (all on the features above), the pretrained Kronos foundation
model, a Kronos + fixed-income blend, and a naive last-price baseline.
Kronos inference is slow on CPU, so here we load its stored results from the
database rather than re-running it.""")

code(
    """from predict_baselines import make_models, recursive_forecast, BACKTEST_ORIGINS, FORECAST_HORIZON
from kronos_utils import evaluate_forecast

ORIGIN = BACKTEST_ORIGINS[2]  # 2026-05-29, the most recent fully-scoreable origin
origin = pd.Timestamp(ORIGIN)
future_idx = fdf.loc[origin:].iloc[1:FORECAST_HORIZON + 1].index
actual = fdf.loc[future_idx, 'close']
train = fdf.loc[:origin].iloc[:-1].dropna(subset=FEATURE_COLS + [TARGET_COL])
print(f"Origin {origin.date()}: {len(train)} training rows, forecasting {len(future_idx)} days\\n")

for name, model in make_models().items():
    model.fit(train[FEATURE_COLS].values, train[TARGET_COL].values)
    pred = recursive_forecast(model, fdf.loc[:origin], future_idx)
    evaluate_forecast(actual, pred['price'], name)"""
)

md("""## 5. Evaluation -- full comparison

Backtest metrics for every model are stored in the database. Lower
MAE/RMSE/MAPE is better; directional accuracy above 50% beats a coin flip.""")

code(
    """with _connect() as con:
    bt = pd.concat([
        pd.read_sql_query("SELECT * FROM kronos_backtest", con),
        pd.read_sql_query("SELECT origin, model, MAE, RMSE, MAPE_pct, DirAcc_pct FROM kronos_fi_backtest", con),
        pd.read_sql_query("SELECT * FROM baselines_backtest", con),
    ])
agg = bt.groupby('model')[['MAE', 'RMSE', 'MAPE_pct', 'DirAcc_pct']].mean().sort_values('MAE')
agg.round(3)"""
)

code(
    """axes = agg[['MAE', 'RMSE', 'MAPE_pct']].plot(kind='bar', figsize=(12, 4), subplots=True,
                     legend=False, color=['#1F4E79', '#4A7EBB', '#8FB3D9'], edgecolor='black')
for ax, m in zip(axes, ['MAE (USD/lb)', 'RMSE (USD/lb)', 'MAPE (%)']):
    ax.set_title(m)
    ax.tick_params(axis='x', rotation=45)
plt.suptitle('Backtest error by model (mean over 3 origins)')
plt.tight_layout()
plt.show()"""
)

code(
    """piv = bt.pivot_table(index='origin', columns='model', values='MAE')
ax = piv.plot(kind='bar', figsize=(12, 4.5), rot=0, edgecolor='black', lw=0.4)
ax.set_title('MAE by backtest origin -- model rankings are regime-dependent')
ax.set_ylabel('MAE (USD/lb)')
ax.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.show()"""
)

md("""### Results summary

- **XGBoost is best on every metric** (MAE 0.209 USD/lb, ~3.4% MAPE, 58.6%
  directional accuracy) and the only model with a meaningful direction edge.
- All three tree ensembles beat the naive baseline by 15-30% on MAE.
- Plain Kronos (pretrained on 5-minute bars) over-extrapolates on daily data
  and finishes last; its fixed-income-corrected blend recovers to mid-pack.
- The **fixed-income series adds real value**: it rescues Kronos and
  `fi_ret_5d` is XGBoost's top feature.
- Live 30-day outlook from 2026-07-31: classical models cluster at +1% to
  +7.5%; the (backtest-weak) Kronos variants call -9% to -15%.

Full analysis: `results.md`; charts: `outputs/fig_*.png`.""")

md("""## 6. Managerial interpretation

*(condensed -- full version in `docs/managerial_interpretation.pdf`)*

- **Can the model help decision-making?** Yes, as one input: a ~3.4% monthly
  error band supports procurement timing and hedge sizing, not speculation.
- **Is the market forecastable?** Partially: consistent 55-60% directional
  accuracy is the signature of a weakly efficient market.
- **Reading a prediction**: the sign advises advancing vs delaying copper
  purchases; at the data cut-off the honest call is "flat to mildly rising".
- **Limitations**: three evaluation windows only; one probable undetected
  corruption (2025-07-31); macro series add little at daily horizon; no
  transaction-cost analysis.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "display_name": "Python 3", "language": "python", "name": "python3",
}

out_path = PROJECT_ROOT / "notebooks" / "copper_analysis.ipynb"
out_path.parent.mkdir(exist_ok=True)
nbf.write(nb, str(out_path))
print(f"wrote {out_path}")

# Execute in place with the project venv's kernel.
import subprocess  # noqa: E402

nb_exe = nbf.read(str(out_path), as_version=4)
proc = subprocess.run(
    [str(PROJECT_ROOT / ".venv" / "Scripts" / "python"), "-m", "nbclient",
     "--help"],
    capture_output=True, text=True,
)
# nbclient has no CLI in all versions; use its API instead.
from nbclient import NotebookClient  # noqa: E402

client = NotebookClient(
    nb_exe, timeout=600, kernel_name="python3",
    resources={"metadata": {"path": str(out_path.parent)}},
)
try:
    client.execute()
except Exception as e:  # noqa: BLE001
    print("execution error:", type(e).__name__, str(e)[:500])
    raise
nbf.write(nb_exe, str(out_path))
print(f"executed and saved {out_path}")

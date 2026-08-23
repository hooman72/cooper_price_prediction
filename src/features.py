"""
features.py
===========
Step 3 -- Feature engineering for the copper modeling table.

The brief (translated from Persian) asks for five families of features:

  1. daily return            (بازده روزانه)
  2. weekly return           (بازده هفتگی)
  3. moving average          (میانگین متحرک)
  4. weekly volatility       (نوسان هفتگی)
  5. past-several-day change (تغییرات چند روز گذشته)

This module computes those on the clean copper close series, assembles macro
context, and builds the modeling matrix. Everything is a pure pandas
transform of the clean/database tables -- no fitting, no leakage -- so it can
safely be rebuilt at any point in the pipeline.

Macro features come from two blocks:

  * US macro block (FRED, Step "macro"): unemployment rate, effective federal
    funds rate, industrial production (YoY) and the trade-weighted dollar
    index momentum. Monthly series are shifted one month forward before
    alignment to approximate the publication lag. CPI YoY and the dollar
    index mean-distance were **removed by backward elimination** (Step 9
    feature selection) -- they carried no incremental signal.
  * Local block: the fixed-income (risk-free rate) series.

The USD/IRR exchange rate is deliberately NOT a feature of the USD-priced
copper model: the rial is a follower of Iranian monetary conditions and is
essentially uncorrelated with the dollar price of copper at daily frequency
(see docs/eda_findings.md). The exchange rate instead gets its own dedicated
model (src/features_usd.py), and the two forecasts are combined into a
copper-in-IRR price at the end of the pipeline (src/predict_copper_irr.py).

Feature definitions
-------------------
ret_1d             daily return, close / close.shift(1) - 1
ret_5d             weekly (5-trading-day) return
ma_20d             20-day moving average distance (the 5/10-day variants
                   were dropped by backward elimination -- redundant with
                   ret_1d/ret_5d and the shorter deltas)
vol_5d             weekly volatility: rolling std of daily returns,
                   annualised by sqrt(252) for interpretability
delta_1d/2d/3d/5d  change of the close over the past 1/2/3/5 trading days
                   (dollar difference, the "past several days' changes")
range_frac         intraday range (high - low) as a fraction of close --
                   intraday volatility/uncertainty signal; added by forward
                   selection (Step 9)
boll_pctb          Bollinger %B: position of the close within its 20-day
                   2-sigma band -- stretch/mean-reversion signal; added by
                   forward selection (Step 9)
unrate             US unemployment rate, % (monthly, release-lag shifted)
fedfunds           effective federal funds rate, % (monthly, release-lag
                   shifted)
indpro_yoy         US industrial production, YoY % (monthly, release-lag
                   shifted)
dtwex_ret_5d       5-day momentum of the trade-weighted dollar index
fi_level           fixed-income rate forward-filled onto the copper calendar
fi_ret_5d          5-day change of the rate (macro momentum)

The set was chosen by evidence, not by guess: ``src/features_extended.py``
builds a 37-feature candidate pool (longer horizons, RSI, ATR, volume
z-score, lagged returns, OHLC structure) and runs forward-then-backward
greedy selection under 5-fold walk-forward CV with LightGBM (table
``feature_selection_history``). The optimized 16-feature set improves CV
MAE by 3.85% over the previous 18-feature set.

Note: DTWEXBGS only starts 2006-01-02, so rows before 2006 have NaN dollar
features; training frames drop them (about 1,250 warm-up rows). range_frac
cannot be recomputed from the close alone, so during the recursive rollout
it is forward-filled at its last observed value like the macro features.

The target used by the models is ``target_1d``: the next trading day's **return**
(one-step-ahead forecasting; models are rolled forward recursively to build a
30-day path, mirroring the Kronos setup). Predicting returns rather than
absolute price keeps the target stationary and prevents linear models from
diverging during the autoregressive rollout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kronos_utils import _connect, load_copper

# Feature groups, in column order. The five required families plus the
# US-macro (FRED) and local fixed-income blocks, plus the two technical
# signals added by Step 9 feature selection.
FEATURE_GROUPS: dict[str, list[str]] = {
    "daily_return": ["ret_1d"],
    "weekly_return": ["ret_5d"],
    "moving_average": ["ma_20d_dist"],
    "weekly_volatility": ["vol_5d"],
    "past_days_change": ["delta_1d", "delta_2d", "delta_3d", "delta_5d"],
    "technical": ["range_frac", "boll_pctb"],
    "macro_us": [
        "unrate", "fedfunds", "indpro_yoy", "dtwex_ret_5d",
    ],
    "macro_local": ["fi_level", "fi_ret_5d"],
}
FEATURE_COLS: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]
TARGET_COL = "target_1d"

# Monthly FRED series are stamped on the 1st of the observation month but
# published ~2-5 weeks later; shifting the stamp one month forward removes
# the look-ahead when forward-filling onto the trading calendar.
RELEASE_LAG_MONTHS = 1


def _load_fred_series(table: str) -> pd.Series:
    """Load a ``fred_*`` table from the database as a date-indexed series."""
    with _connect() as con:
        df = pd.read_sql_query(f"SELECT date, value FROM {table} ORDER BY date", con)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["value"].astype(float)


def align_monthly(series: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    """Forward-fill a monthly series onto ``target_index`` after the release shift."""
    shifted = series.copy()
    shifted.index = shifted.index + pd.offsets.DateOffset(months=RELEASE_LAG_MONTHS)
    return shifted.reindex(target_index, method="ffill")


def build_us_macro(index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Build the FRED US-macro feature block on the copper trading calendar.

    Monthly levels (unrate, fedfunds) enter as levels, industrial production
    as a 12-month growth rate; the daily dollar index enters as momentum.
    CPI YoY and the dollar-index mean distance were removed by backward
    elimination in Step 9 (no incremental signal).
    """
    unrate = align_monthly(_load_fred_series("fred_unrate"), index)
    fedfunds = align_monthly(_load_fred_series("fred_fedfunds"), index)
    indpro = _load_fred_series("fred_indpro")
    indpro_yoy = align_monthly(indpro.pct_change(12) * 100.0, index)

    dtwex = _load_fred_series("fred_dtwexbgs").reindex(index, method="ffill")

    out = pd.DataFrame(index=index)
    out["unrate"] = unrate
    out["fedfunds"] = fedfunds
    out["indpro_yoy"] = indpro_yoy
    out["dtwex_ret_5d"] = dtwex.pct_change(5)
    return out


def build_features() -> pd.DataFrame:
    """Return the modeling DataFrame indexed by copper trading date."""
    copper = load_copper()
    close = copper["close"]

    with _connect() as con:
        fi = pd.read_sql_query(
            "SELECT date, weekly_return FROM fixed_income_clean ORDER BY date", con
        )
    fi["date"] = pd.to_datetime(fi["date"])
    fi = fi.set_index("date")["weekly_return"]

    df = pd.DataFrame(index=copper.index)
    df["close"] = close

    # 1) daily return
    df["ret_1d"] = close.pct_change()

    # 2) weekly return (5 trading days)
    df["ret_5d"] = close.pct_change(5)

    # 3) moving average: 20-day distance (5/10-day dropped by selection).
    ma20 = close.rolling(20).mean()
    df["ma_20d_dist"] = close / ma20 - 1.0

    # 4) weekly volatility: rolling std of daily returns, annualised
    df["vol_5d"] = df["ret_1d"].rolling(5).std() * np.sqrt(252)

    # 5) past several days' changes (dollar deltas)
    for lag in (1, 2, 3, 5):
        df[f"delta_{lag}d"] = close.diff(lag)

    # 6) Technical indicators added by Step 9 forward selection.
    # Intraday range as a fraction of close.
    df["range_frac"] = (copper["high"] - copper["low"]) / close
    # Bollinger %B: position of close within its 20-day 2-sigma band.
    sd20 = close.rolling(20).std()
    df["boll_pctb"] = (close - ma20) / (2.0 * sd20.replace(0.0, np.nan))

    # Macro context, forward-filled onto the copper calendar.
    us_macro = build_us_macro(copper.index)
    for col in us_macro.columns:
        df[col] = us_macro[col]

    fi_aligned = fi.reindex(copper.index, method="ffill")
    df["fi_level"] = fi_aligned
    df["fi_ret_5d"] = fi_aligned.diff(5)

    # One-step-ahead target: next trading day's return (stationary, bounded).
    df[TARGET_COL] = close.pct_change().shift(-1)

    # Keep volume for completeness; rows with NaN features are dropped by the
    # model scripts after the train/test split is fixed by date.
    df["volume"] = copper["volume"]
    return df


def make_training_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the warm-up rows (NaN features) and the last row (NaN target)."""
    return df.dropna(subset=FEATURE_COLS + [TARGET_COL])

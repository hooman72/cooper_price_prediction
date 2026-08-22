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

This module computes those on the clean copper close series, plus macro
context columns from the fixed-income (risk-free rate) series, and assembles
the modeling matrix. Everything is a pure pandas transform of the ``*_clean``
tables -- no fitting, no leakage -- so it can safely be rebuilt at any point
in the pipeline.

Feature definitions
-------------------
ret_1d             daily return, close / close.shift(1) - 1
ret_5d             weekly (5-trading-day) return
ma_5d, ma_10d,     simple moving averages of the close and their relative
ma_20d             distance from the close (close/ma - 1) -- the classic
                   moving-average "distance" signals
vol_5d             weekly volatility: rolling std of daily returns,
                   annualised by sqrt(252) for interpretability
delta_1d/2d/3d/5d  change of the close over the past 1/2/3/5 trading days
                   (dollar difference, the "past several days' changes")
fi_level           fixed-income rate forward-filled onto the copper calendar
fi_ret_5d          5-day change of the rate (macro momentum)
usd_irr_ret_5d     5-day change of log(USD/IRR) (exchange-rate momentum)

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

# Feature groups, in column order. Groups map 1:1 to the brief's five items
# plus a macro group from the other two tables.
FEATURE_GROUPS: dict[str, list[str]] = {
    "daily_return": ["ret_1d"],
    "weekly_return": ["ret_5d"],
    "moving_average": ["ma_5d_dist", "ma_10d_dist", "ma_20d_dist"],
    "weekly_volatility": ["vol_5d"],
    "past_days_change": ["delta_1d", "delta_2d", "delta_3d", "delta_5d"],
    "macro": ["fi_level", "fi_ret_5d", "usd_irr_ret_5d"],
}
FEATURE_COLS: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]
TARGET_COL = "target_1d"


def build_features() -> pd.DataFrame:
    """Return the modeling DataFrame indexed by copper trading date."""
    copper = load_copper()
    close = copper["close"]

    with _connect() as con:
        fi = pd.read_sql_query(
            "SELECT date, weekly_return FROM fixed_income_clean ORDER BY date", con
        )
        usd = pd.read_sql_query(
            "SELECT date, usd_price FROM usd_irr_clean ORDER BY date", con
        )
    fi["date"] = pd.to_datetime(fi["date"])
    usd["date"] = pd.to_datetime(usd["date"])
    fi = fi.set_index("date")["weekly_return"]
    usd = usd.set_index("date")["usd_price"]

    df = pd.DataFrame(index=copper.index)
    df["close"] = close

    # 1) daily return
    df["ret_1d"] = close.pct_change()

    # 2) weekly return (5 trading days)
    df["ret_5d"] = close.pct_change(5)

    # 3) moving averages: relative distance of close from each SMA
    for w in (5, 10, 20):
        ma = close.rolling(w).mean()
        df[f"ma_{w}d_dist"] = close / ma - 1.0

    # 4) weekly volatility: rolling std of daily returns, annualised
    df["vol_5d"] = df["ret_1d"].rolling(5).std() * np.sqrt(252)

    # 5) past several days' changes (dollar deltas)
    for lag in (1, 2, 3, 5):
        df[f"delta_{lag}d"] = close.diff(lag)

    # Macro context, forward-filled onto the copper calendar.
    fi_aligned = fi.reindex(copper.index, method="ffill")
    usd_aligned = usd.reindex(copper.index, method="ffill")
    df["fi_level"] = fi_aligned
    df["fi_ret_5d"] = fi_aligned.diff(5)
    df["usd_irr_ret_5d"] = np.log(usd_aligned).diff(5)

    # One-step-ahead target: next trading day's return (stationary, bounded).
    df[TARGET_COL] = close.pct_change().shift(-1)

    # Keep volume for completeness; rows with NaN features are dropped by the
    # model scripts after the train/test split is fixed by date.
    df["volume"] = copper["volume"]
    return df


def make_training_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the warm-up rows (NaN features) and the last row (NaN target)."""
    return df.dropna(subset=FEATURE_COLS + [TARGET_COL])

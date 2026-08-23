"""
features_usd.py
===============
Feature engineering for the USD/IRR exchange-rate model (Prediction 2).

The project's modelling goal is copper priced in rial. The rial price of the
dollar is a follower of Iranian monetary conditions and is essentially
uncorrelated with the dollar price of copper (docs/eda_findings.md), so it is
modelled separately here and combined with the copper forecast at the end of
the pipeline (src/predict_copper_irr.py), instead of being used as a copper
feature.

Calendar
--------
The rial series is gapless daily, but the combined rial-priced copper product
lives on the copper trading calendar (the two deliverables must share dates).
This module therefore reindexes USD/IRR onto the **copper trading days where
USD/IRR is observed** (i.e. copper dates up to 2026-05-04, the rial series'
last day) and forward-fills nothing beyond that edge -- rows after the rial
data ends simply do not exist in this frame. Friday rial values are the Step
2 interpolated `missing_day` rows and are absorbed by the forward-fill; the
only genuinely unobserved rial days dropped are Saturdays, whose close is
carried into the following Monday by construction.

Feature definitions
-------------------
All price features are computed in **log space**: the rial went from ~8,000 to
~1.8M over the sample, so raw differences would be dominated by the last
devaluation regime, while log differences are comparable across 25 years.

The set was chosen by evidence: ``src/features_usd_extended.py`` builds a
candidate pool (longer horizons, trend distance, drawdown, lagged returns,
US macro momentum) and runs forward-then-backward greedy selection under
5-fold walk-forward CV with LightGBM. The optimized 8-feature set improves
CV MAE by 21.9% over the original 16-feature set. Most macro and
fixed-income features were eliminated -- the rial is best predicted by its
own recent returns, moving-average distances, and the fed funds rate.

log_ret_1d          daily log return of the rial price of USD
ma_5d/20d_dist      distance of the rate from its 5/20-day moving averages
log_delta_1d/3d/5d  1/3/5-day change of log(rate)
fedfunds            US effective federal funds rate (monthly, release-shifted)
log_ret_1d_lag5     daily log return lagged 5 days (weekly autocorrelation)

The target is ``target_1d``: the next day's log return -- same recursive
one-step-ahead protocol as the copper model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features import _load_fred_series, align_monthly
from kronos_utils import _connect, load_copper

FEATURE_GROUPS_USD: dict[str, list[str]] = {
    "daily_return": ["log_ret_1d"],
    "moving_average": ["ma_5d_dist", "ma_20d_dist"],
    "past_days_change": ["log_delta_1d", "log_delta_3d", "log_delta_5d"],
    "macro_us": ["fedfunds"],
    "autocorr": ["log_ret_1d_lag5"],
}
FEATURE_COLS_USD: list[str] = [c for cols in FEATURE_GROUPS_USD.values() for c in cols]
TARGET_COL_USD = "target_1d"


def load_usd_common() -> pd.Series:
    """
    Return USD/IRR on the copper trading days where it is observed.

    The result is indexed by the copper calendar truncated at the rial
    series' last date, so copper and USD frames align exactly for the
    combined (rial-priced copper) pipeline.
    """
    with _connect() as con:
        usd = pd.read_sql_query(
            "SELECT date, usd_price FROM usd_irr_clean ORDER BY date", con
        )
    usd["date"] = pd.to_datetime(usd["date"])
    usd = usd.set_index("date")["usd_price"]

    copper_idx = load_copper().index
    last_usd = usd.index.max()
    target_idx = copper_idx[copper_idx <= last_usd]
    return usd.reindex(target_idx, method="ffill")


def build_usd_features() -> pd.DataFrame:
    """Return the USD/IRR modeling frame on the common copper calendar."""
    usd = load_usd_common()
    logp = np.log(usd)

    df = pd.DataFrame(index=usd.index)
    df["usd_price"] = usd

    # Price features in log space (comparable across devaluation regimes).
    df["log_ret_1d"] = logp.diff()
    for w in (5, 20):
        ma = usd.rolling(w).mean()
        df[f"ma_{w}d_dist"] = usd / ma - 1.0
    for lag in (1, 3, 5):
        df[f"log_delta_{lag}d"] = logp.diff(lag)
    df["log_ret_1d_lag5"] = df["log_ret_1d"].shift(5)

    # US macro (the only surviving macro block after selection).
    df["fedfunds"] = align_monthly(_load_fred_series("fred_fedfunds"), usd.index)

    # One-step-ahead target: next day's log return.
    df[TARGET_COL_USD] = df["log_ret_1d"].shift(-1)
    return df


def make_training_matrix_usd(df: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up rows (NaN features) and the last row (NaN target)."""
    return df.dropna(subset=FEATURE_COLS_USD + [TARGET_COL_USD])

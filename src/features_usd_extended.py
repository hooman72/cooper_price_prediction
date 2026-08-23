"""
features_usd_extended.py
========================
Extended feature-engineering experiment for the USD/IRR model (mirrors
``src/features_extended.py`` for the copper-USD leg).

Builds a rich candidate pool on top of the current 15 log-space USD
features and runs forward-then-backward greedy selection under 5-fold
walk-forward CV with LightGBM, scoring validation MAE of the next-day log
return.

Candidates add, on top of the current families:

  * **Longer horizons**: 10-day log return, 60-day log return (devaluation
    momentum at slower frequencies), 10/20-day volatility.
  * **Distance from trend**: close vs 50/200-day moving averages in log
    space -- how stretched the rate is from its long-run trend.
  * **Lagged returns**: ret_1d lags 1-5 (rial autocorrelation).
  * **Drawdown**: distance from the running 252-day max -- classic
    devaluation-episode shape feature.
  * **US macro momentum**: 5-day dollar-index momentum lags, fed-funds
    12-month change (US policy tightening episodes).

Run with::

    .venv/Scripts/python src/features_usd_extended.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import _load_fred_series, align_monthly  # noqa: E402
from features_extended import backward_eliminate, forward_select  # noqa: E402
from features_usd import (  # noqa: E402
    FEATURE_COLS_USD,
    TARGET_COL_USD,
    build_usd_features,
)
from kronos_utils import DB_PATH  # noqa: E402

BASE_FEATURES = FEATURE_COLS_USD.copy()

CANDIDATE_COLS = [
    # longer horizons
    "log_ret_10d", "log_ret_60d", "vol_10d", "vol_20d",
    # distance from trend
    "log_ma50_dist", "log_ma200_dist",
    # lagged returns
    "log_ret_1d_lag1", "log_ret_1d_lag2", "log_ret_1d_lag3", "log_ret_1d_lag5",
    # drawdown
    "dd_252d",
    # US macro momentum
    "fedfunds_chg_12m", "dtwex_ret_5d_lag1",
]


def build_usd_candidate_pool() -> pd.DataFrame:
    """Build the full USD/IRR candidate feature frame on the common calendar."""
    base = build_usd_features()  # current 15 features + usd_price/target
    usd = base["usd_price"]
    logp = np.log(usd)

    pool = pd.DataFrame(index=base.index)
    for c in BASE_FEATURES:
        pool[c] = base[c]

    # longer horizons
    pool["log_ret_10d"] = logp.diff(10)
    pool["log_ret_60d"] = logp.diff(60)
    pool["vol_10d"] = base["log_ret_1d"].rolling(10).std() * np.sqrt(252)
    pool["vol_20d"] = base["log_ret_1d"].rolling(20).std() * np.sqrt(252)

    # distance from trend (log space)
    pool["log_ma50_dist"] = logp - logp.rolling(50).mean()
    pool["log_ma200_dist"] = logp - logp.rolling(200).mean()

    # lagged returns
    for lag in (1, 2, 3, 5):
        pool[f"log_ret_1d_lag{lag}"] = base["log_ret_1d"].shift(lag)

    # drawdown from running 252-day max (log space)
    pool["dd_252d"] = logp - logp.rolling(252).max()

    # US macro momentum
    ff = _load_fred_series("fred_fedfunds")
    ff_chg = ff.diff(12)
    pool["fedfunds_chg_12m"] = align_monthly(ff_chg, base.index)
    dtwex = _load_fred_series("fred_dtwexbgs").reindex(base.index, method="ffill")
    pool["dtwex_ret_5d_lag1"] = dtwex.pct_change(5).shift(1)

    pool[TARGET_COL_USD] = base[TARGET_COL_USD]
    return pool


def main() -> None:
    import sqlite3  # noqa: PLC0415

    # cv_mae / forward_select / backward_eliminate reference TARGET_COL from
    # features.py; alias for the USD target by monkey-patching the module
    # global they read.
    import features_extended as fe  # noqa: PLC0415

    print("Building USD/IRR candidate feature pool ...")
    pool = build_usd_candidate_pool()
    n_complete = pool.dropna(subset=BASE_FEATURES + CANDIDATE_COLS + [TARGET_COL_USD]).shape[0]
    print(f"Pool: {len(pool)} rows, {len(BASE_FEATURES)} base + "
          f"{len(CANDIDATE_COLS)} candidates = {len(BASE_FEATURES) + len(CANDIDATE_COLS)} total")
    print(f"Complete rows (no NaN in any feature): {n_complete}")

    # Swap the target column in the shared helpers for this run.
    orig_target = fe.__dict__.get("TARGET_COL")
    fe.TARGET_COL = TARGET_COL_USD
    try:
        print("\n=== Forward selection (walk-forward CV, LightGBM) ===")
        selected, history = forward_select(pool, BASE_FEATURES, CANDIDATE_COLS, n_folds=5)

        print(f"\n=== Backward elimination (from the {len(selected)}-feature set) ===")
        kept, back_history = backward_eliminate(pool, selected, n_folds=5)
    finally:
        fe.TARGET_COL = orig_target

    print(f"\n=== Result ===")
    print(f"Base features ({len(BASE_FEATURES)}): {BASE_FEATURES}")
    added = [h[0] for h in history if h[0] is not None]
    print(f"Added by selection ({len(added)}): {added}")
    dropped = [h[0] for h in back_history if h[0] is not None]
    print(f"Dropped by elimination ({len(dropped)}): {dropped}")
    print(f"Final feature set ({len(kept)}): {kept}")
    print(f"CV MAE: base {history[0][1]:.6f} -> final {back_history[-1][1]:.6f} "
          f"({(back_history[-1][1] / history[0][1] - 1) * 100:+.2f}%)")

    out = pd.DataFrame([
        {"step": i, "added": h[0], "cv_mae": h[1],
         "n_features": len(BASE_FEATURES) + i}
        for i, h in enumerate(history)
    ] + [
        {"step": len(history) + i, "added": None, "dropped": h[0],
         "cv_mae": h[1], "n_features": len(selected) - i}
        for i, h in enumerate(back_history)
    ])
    with sqlite3.connect(DB_PATH) as con:
        con.execute("DROP TABLE IF EXISTS usd_feature_selection_history")
        out.to_sql("usd_feature_selection_history", con, index=False)
        con.execute("DROP TABLE IF EXISTS usd_feature_selection_chosen")
        pd.DataFrame({"feature": kept}).to_sql(
            "usd_feature_selection_chosen", con, index=False
        )
    print(f"\nStored -> tables 'usd_feature_selection_history', "
          f"'usd_feature_selection_chosen'")


if __name__ == "__main__":
    main()

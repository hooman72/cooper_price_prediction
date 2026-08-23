"""
compare_feature_sets.py
=======================
Controlled comparison of the old vs new copper feature sets.

The v2 feature set (FRED US macro) starts training in 2006 because the
trade-weighted dollar index (DTWEXBGS) only exists from 2006-01-02, while the
v1 feature set trained from 2001. The raw old-vs-new backtest numbers
(``baselines_backtest_v1`` vs ``baselines_backtest``) therefore conflate two
changes: the feature set AND five years less training data.

This script isolates the two effects by scoring **three** variants on the
same rolling origins with the same models:

  A. v1 features (13 cols, incl. ``usd_irr_ret_5d``), train from 2001
     -- the original study (read from ``baselines_backtest_v1``).
  B. v1 features, train from 2006  -- isolates the training-window effect.
  C. v2 features (17 cols, FRED US macro, no usd_irr), train from 2006
     -- the current study (read from ``baselines_backtest``).

B vs A shows what the shorter window alone costs; C vs B shows what the new
features alone add or remove on the identical training window.

Outputs: table ``feature_set_comparison`` and prints the summary.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features  # noqa: E402
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    evaluate_forecast,
)
from predict_baselines import make_models, recursive_forecast  # noqa: E402

BACKTEST_ORIGINS = ["2026-03-31", "2026-04-30", "2026-05-29"]

# v1 feature list (before the FRED step) -- kept here for reproducibility.
V1_FEATURE_COLS = [
    "ret_1d", "ret_5d",
    "ma_5d_dist", "ma_10d_dist", "ma_20d_dist",
    "vol_5d",
    "delta_1d", "delta_2d", "delta_3d", "delta_5d",
    "fi_level", "fi_ret_5d", "usd_irr_ret_5d",
]
TARGET_COL = "target_1d"


def build_v1_features() -> pd.DataFrame:
    """Rebuild the v1 (13-feature) frame: v2 price block + old macro block."""
    from kronos_utils import _connect  # noqa: PLC0415

    base = build_features()  # has close/price block + v2 macros
    with _connect() as con:
        usd = pd.read_sql_query(
            "SELECT date, usd_price FROM usd_irr_clean ORDER BY date", con
        )
    usd["date"] = pd.to_datetime(usd["date"])
    usd = usd.set_index("date")["usd_price"]

    df = pd.DataFrame(index=base.index)
    df["close"] = base["close"]
    df["ret_1d"] = base["ret_1d"]
    df["ret_5d"] = base["ret_5d"]
    for c in ["ma_5d_dist", "ma_10d_dist", "ma_20d_dist", "vol_5d",
              "delta_1d", "delta_2d", "delta_3d", "delta_5d"]:
        df[c] = base[c]
    df["fi_level"] = base["fi_level"]
    df["fi_ret_5d"] = base["fi_ret_5d"]
    usd_aligned = usd.reindex(base.index, method="ffill")
    df["usd_irr_ret_5d"] = np.log(usd_aligned).diff(5)
    df[TARGET_COL] = base[TARGET_COL]
    return df


def run_variant(
    label: str,
    features_df: pd.DataFrame,
    feature_cols: list[str],
    train_start: str | None,
) -> list[dict]:
    """Score the four classical models on the shared origins for one variant."""
    if train_start is not None:
        features_df = features_df.loc[train_start:]
    rows: list[dict] = []
    models = make_models()
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        future_idx = features_df.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            continue
        actual = features_df.loc[future_idx, "close"]
        train = features_df.loc[:origin].iloc[:-1].dropna(
            subset=feature_cols + [TARGET_COL]
        )
        for name, model in models.items():
            model.fit(train[feature_cols].values, train[TARGET_COL].values)
            # Recursive rollout recomputes the shared price block; macro
            # columns (both variants') are forward-filled by the rollout.
            pred = recursive_forecast(
                model, features_df.loc[:origin], future_idx, feature_cols=feature_cols
            )
            m = evaluate_forecast(
                actual, pred["price"], f"{label}:{name:<18} {origin.date()}"
            )
            rows.append({
                "variant": label, "origin": origin_str,
                "model": name, **m,
            })
    return rows


def main() -> None:
    print(f"Database: {DB_PATH}")
    v1 = build_v1_features()
    v2 = build_features()

    all_rows: list[dict] = []

    # A: v1 features, full 2001 history -- from the stored v1 backtest.
    with sqlite3.connect(DB_PATH) as con:
        v1_full = pd.read_sql_query("SELECT * FROM baselines_backtest_v1", con)
    for _, r in v1_full.iterrows():
        all_rows.append({"variant": "A_v1_2001", **r.to_dict()})

    # B: v1 features, training window clipped to 2006 (matches v2's coverage).
    b_rows = run_variant("B_v1_2006", v1, V1_FEATURE_COLS, "2006-01-31")
    for r in b_rows:
        r["variant"] = "B_v1_2006"
    all_rows += b_rows

    # C: v2 features (FRED), from the stored current backtest.
    with sqlite3.connect(DB_PATH) as con:
        v2_full = pd.read_sql_query("SELECT * FROM baselines_backtest", con)
    for _, r in v2_full.iterrows():
        all_rows.append({"variant": "C_v2_2006", **r.to_dict()})

    df = pd.DataFrame(all_rows)
    summary = df.groupby(["variant", "model"])[
        ["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]
    ].mean().round(3)
    print("\n=== Controlled feature-set comparison (mean across 3 origins) ===")
    print(summary.sort_values("MAE").to_string())

    with sqlite3.connect(DB_PATH) as con:
        con.execute("DROP TABLE IF EXISTS feature_set_comparison")
        df.to_sql("feature_set_comparison", con, index=False)
        out_summary = summary.reset_index()
        con.execute("DROP TABLE IF EXISTS feature_set_comparison_summary")
        out_summary.to_sql("feature_set_comparison_summary", con, index=False)
    print("\nStored -> tables 'feature_set_comparison', "
          "'feature_set_comparison_summary'")


if __name__ == "__main__":
    main()

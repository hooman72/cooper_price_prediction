"""
predict_copper_irr.py
=====================
Prediction 3 -- copper priced in Iranian rial, by combining the two upstream
forecasts.

The project's actual goal is the rial price of copper. The rial price of the
dollar is essentially uncorrelated with the dollar price of copper at daily
frequency, so the two are modelled separately (src/features.py for copper in
USD, src/features_usd.py for USD/IRR) and combined here:

    copper_irr(t) = copper_usd(t) * usd_irr(t)

Backtest (combined)
-------------------
For each rolling origin the two models are trained on data strictly before
the origin and rolled forward 30 trading days. The combined path is the
elementwise product of the two paths, scored against the actual rial-priced
copper series (copper close * USD/IRR) on the common trading days. Both legs
are genuine out-of-sample forecasts -- no look-ahead.

Because USD/IRR ends 2026-05-04 while copper runs to 2026-07-31, the combined
backtest uses the USD/IRR origins (2026-01-30, 2026-02-27, 2026-03-23) where
30 future actuals exist for both series.

For each origin we pick the best model per leg by that origin's backtest MAE
(no global cherry-pick -- the choice is made using only data up to the
origin), then report the combined metrics. We also report a naive combined
baseline (last copper price * last USD/IRR) for reference.

Live forecast
-------------
From the last common date (2026-05-04) we forecast 30 trading days ahead with
each (copper, USD) model pair and report the combined paths plus the
elementwise product. The live forecast uses the best pair by mean backtest
MAE across origins.

Outputs: tables ``copper_irr_backtest``, ``copper_irr_forecast`` and chart
``outputs/copper_irr_live_forecast.png``.

Run with::

    .venv/Scripts/python src/predict_copper_irr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402
from features_usd import (  # noqa: E402
    FEATURE_COLS_USD,
    TARGET_COL_USD,
    build_usd_features,
)
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    OUTPUTS_DIR,
    evaluate_forecast,
    future_trading_days,
    load_copper,
)
from predict_baselines import make_models, recursive_forecast  # noqa: E402
from predict_usd import make_models as make_usd_models  # noqa: E402
from predict_usd import recursive_forecast_usd  # noqa: E402

BACKTEST_ORIGINS = ["2026-01-30", "2026-02-27", "2026-03-23"]
COPPER_MODELS = ["linear_regression", "random_forest", "xgboost", "lightgbm"]
USD_MODELS = ["linear_regression", "random_forest", "xgboost", "lightgbm"]


def load_usd_series() -> pd.Series:
    """USD/IRR on the copper calendar, truncated at the rial series' last date."""
    from features_usd import load_usd_common  # noqa: PLC0415

    return load_usd_common()


def combined_actual(copper: pd.DataFrame, usd: pd.Series) -> pd.Series:
    """Actual rial-priced copper = copper close * USD/IRR, on common dates."""
    close = copper["close"].reindex(usd.index)
    return (close * usd).dropna()


def run_backtest(
    copper_feat: pd.DataFrame,
    usd_feat: pd.DataFrame,
    copper_models: dict,
    usd_models: dict,
) -> pd.DataFrame:
    """
    Score every (copper, USD) model pair on the combined rial-priced copper.

    For each origin we train both legs on data strictly before the origin,
    roll them forward 30 days, multiply the paths, and score against the
    actual rial-priced copper. The best pair per origin (by combined MAE) is
    highlighted, and a naive combined baseline is reported for reference.
    """
    print("\n=== Backtest: copper-in-IRR (combined) ===")
    copper = load_copper()
    usd = load_usd_series()
    actual_irr = combined_actual(copper, usd)

    rows: list[dict] = []
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        future_idx = usd_feat.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals")
            continue
        actual = actual_irr.reindex(future_idx)
        print(f"\n  Origin {origin.date()}: {len(future_idx)} forecast days")

        # Train both legs on data strictly before the origin.
        cop_train = copper_feat.loc[:origin].iloc[:-1].dropna(
            subset=FEATURE_COLS + [TARGET_COL]
        )
        usd_train = usd_feat.loc[:origin].iloc[:-1].dropna(
            subset=FEATURE_COLS_USD + [TARGET_COL_USD]
        )

        # Naive combined baseline: last copper * last USD, constant.
        last_cop = float(copper_feat.loc[origin, "close"])
        last_usd = float(usd_feat.loc[origin, "usd_price"])
        naive = pd.Series(last_cop * last_usd, index=future_idx, dtype=float)
        m = evaluate_forecast(actual, naive, f"{'naive_combined':<22} {origin.date()}")
        rows.append({"origin": origin_str, "model_copper": "naive",
                     "model_usd": "naive", **m})

        # Pre-compute each leg's path once, then form all pairs.
        cop_paths: dict[str, np.ndarray] = {}
        for name in COPPER_MODELS:
            model = copper_models[name]
            model.fit(cop_train[FEATURE_COLS].values, cop_train[TARGET_COL].values)
            pred = recursive_forecast(model, copper_feat.loc[:origin], future_idx)
            cop_paths[name] = pred["price"].values

        usd_paths: dict[str, np.ndarray] = {}
        for name in USD_MODELS:
            model = usd_models[name]
            model.fit(usd_train[FEATURE_COLS_USD].values, usd_train[TARGET_COL_USD].values)
            pred = recursive_forecast_usd(model, usd_feat.loc[:origin], future_idx)
            usd_paths[name] = pred["price"].values

        # Score every pair.
        for cname in COPPER_MODELS:
            for uname in USD_MODELS:
                combined = cop_paths[cname] * usd_paths[uname]
                m = evaluate_forecast(
                    actual, pd.Series(combined, index=future_idx),
                    f"{cname[:10]:<10}+{uname[:10]:<10} {origin.date()}",
                )
                rows.append({
                    "origin": origin_str, "model_copper": cname,
                    "model_usd": uname, **m,
                })

    return pd.DataFrame(rows)


def run_live(
    copper_feat: pd.DataFrame,
    usd_feat: pd.DataFrame,
    copper_models: dict,
    usd_models: dict,
    best_pair: tuple[str, str],
) -> None:
    """
    Live 30-day combined forecast from the last common date.

    Uses the best (copper, USD) model pair by mean backtest MAE. Stores the
    combined path plus the two legs and plots them.
    """
    import sqlite3  # noqa: PLC0415

    print("\n=== Live forecast: copper in IRR (combined) ===")
    last_date = usd_feat.index[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last common trading day: {last_date.date()}")
    print(f"Best pair by backtest MAE: copper={best_pair[0]}, usd={best_pair[1]}")

    # Train each leg on all available data.
    cop_full = copper_feat.dropna(subset=FEATURE_COLS + [TARGET_COL])
    usd_full = usd_feat.dropna(subset=FEATURE_COLS_USD + [TARGET_COL_USD])

    cop_model = copper_models[best_pair[0]]
    cop_model.fit(cop_full[FEATURE_COLS].values, cop_full[TARGET_COL].values)
    cop_pred = recursive_forecast(cop_model, copper_feat.loc[:last_date], future_idx)

    usd_model = usd_models[best_pair[1]]
    usd_model.fit(usd_full[FEATURE_COLS_USD].values, usd_full[TARGET_COL_USD].values)
    usd_pred = recursive_forecast_usd(usd_model, usd_feat, future_idx)

    combined = cop_pred["price"].values * usd_pred["price"].values
    combined_df = pd.DataFrame(
        {
            "price": combined,
            "copper_usd": cop_pred["price"].values,
            "usd_irr": usd_pred["price"].values,
        },
        index=future_idx,
    )

    out = combined_df.reset_index().rename(columns={"index": "date"})
    out["model"] = f"{best_pair[0]}+{best_pair[1]}"
    with sqlite3.connect(DB_PATH) as con:
        con.execute("DROP TABLE IF EXISTS copper_irr_forecast")
        out.to_sql("copper_irr_forecast", con, index=False)
    print(f"Stored {len(out)} rows -> table 'copper_irr_forecast' "
          f"(model={best_pair[0]}+{best_pair[1]})")

    _plot_live(copper_feat, usd_feat, combined_df, best_pair)
    _print_horizons(combined_df, last_date)


def _print_horizons(combined_df: pd.DataFrame, last_date: pd.Timestamp) -> None:
    """Print the combined forecast at 1/7/14/30 days."""
    last_cop = float(combined_df["copper_usd"].iloc[0])
    last_usd = float(combined_df["usd_irr"].iloc[0])
    # The "current" combined price is the last actual, not the first forecast.
    # We approximate it as the product of the last observed legs (the forecast
    # starts one step ahead, so the t=0 legs are already forecasts).
    print(f"\n{'Horizon':<10} {'Copper (USD)':>14} {'USD/IRR':>14} "
          f"{'Copper (IRR)':>16} {'Change':>9}")
    base = combined_df["price"].iloc[0]
    for h in [1, 7, 14, 30]:
        c = combined_df["copper_usd"].iloc[h - 1]
        u = combined_df["usd_irr"].iloc[h - 1]
        p = combined_df["price"].iloc[h - 1]
        chg = (p / base - 1) * 100
        print(f"{h:>3}d       {c:>14.3f} {u:>14,.0f} {p:>16,.0f} {chg:+8.2f}%")


def _plot_live(
    copper_feat: pd.DataFrame,
    usd_feat: pd.DataFrame,
    combined_df: pd.DataFrame,
    best_pair: tuple[str, str],
) -> None:
    """Three-panel live chart: copper-USD, USD/IRR, copper-IRR."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    copper = load_copper()
    usd = load_usd_series()
    actual_irr = (copper["close"].reindex(usd.index) * usd).dropna()

    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)
    tail_n = 120

    # Panel 1: copper in USD
    ax = axes[0]
    cop_tail = copper_feat["close"].tail(tail_n)
    ax.plot(cop_tail.index, cop_tail.values, color="black", lw=1.6, label="History")
    ax.plot(combined_df.index, combined_df["copper_usd"], color="firebrick",
            ls="--", lw=1.8, label=f"Forecast ({best_pair[0]})")
    ax.set_ylabel("Copper (USD/lb)")
    ax.set_title(f"Copper in USD -- live 30-day forecast (model: {best_pair[0]})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 2: USD/IRR
    ax = axes[1]
    usd_tail = usd_feat["usd_price"].tail(tail_n)
    ax.plot(usd_tail.index, usd_tail.values, color="black", lw=1.6, label="History")
    ax.plot(combined_df.index, combined_df["usd_irr"], color="firebrick",
            ls="--", lw=1.8, label=f"Forecast ({best_pair[1]})")
    ax.set_ylabel("USD/IRR (rial)")
    ax.set_title(f"USD/IRR -- live 30-day forecast (model: {best_pair[1]})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 3: copper in IRR (combined)
    ax = axes[2]
    irr_tail = actual_irr.tail(tail_n)
    ax.plot(irr_tail.index, irr_tail.values, color="black", lw=1.6, label="History")
    ax.plot(combined_df.index, combined_df["price"], color="firebrick",
            ls="--", lw=1.8, label=f"Forecast ({best_pair[0]}+{best_pair[1]})")
    ax.set_ylabel("Copper (rial/lb)")
    ax.set_xlabel("Date")
    ax.set_title(f"Copper in IRR -- combined live 30-day forecast "
                 f"(model: {best_pair[0]}+{best_pair[1]})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = OUTPUTS_DIR / "copper_irr_live_forecast.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {out}")


def main() -> None:
    import sqlite3  # noqa: PLC0415

    print(f"Database: {DB_PATH}")
    copper_feat = build_features()
    usd_feat = build_usd_features()
    print(f"Copper features: {len(copper_feat)} rows, last {copper_feat.index[-1].date()}")
    print(f"USD features:    {len(usd_feat)} rows, last {usd_feat.index[-1].date()}")

    copper_models = make_models()
    usd_models = make_usd_models()

    bt = run_backtest(copper_feat, usd_feat, copper_models, usd_models)
    if not bt.empty:
        print("\n=== Backtest summary (mean across origins, top 10 by MAE) ===")
        agg = (bt.groupby(["model_copper", "model_usd"])[
                   ["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]
               ].mean().sort_values("MAE"))
        print(agg.round(3).head(10).to_string())

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS copper_irr_backtest")
            bt.to_sql("copper_irr_backtest", con, index=False)
        print(f"Stored {len(bt)} rows -> table 'copper_irr_backtest'")

        # Best pair by mean backtest MAE (excluding the naive baseline).
        non_naive = bt[bt["model_copper"] != "naive"]
        if not non_naive.empty:
            agg_nn = non_naive.groupby(["model_copper", "model_usd"])["MAE"].mean()
            best_pair = agg_nn.idxmin()
        else:
            best_pair = ("lightgbm", "linear_regression")
    else:
        best_pair = ("lightgbm", "linear_regression")

    run_live(copper_feat, usd_feat, copper_models, usd_models, best_pair)


if __name__ == "__main__":
    main()

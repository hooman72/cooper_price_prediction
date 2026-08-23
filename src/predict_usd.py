"""
predict_usd.py
==============
Prediction 2 -- forecasting the USD/IRR exchange rate.

The project's final deliverable is copper priced in rial. Since the rial is
unrelated to the dollar price of copper, it gets its own model here; the
combined rial-priced copper forecast is produced by src/predict_copper_irr.py.

Protocol (mirrors predict_baselines.py so results are comparable):

  * Same four classical models (LinearRegression / RandomForest / XGBoost /
    LightGBM) plus a naive last-rate baseline.
  * Recursive one-step-ahead rollout over a 30-trading-day horizon on the
    copper calendar (the rial frame is reindexed onto copper trading days by
    src/features_usd.py, so the two pipelines share dates).
  * Same metric suite: MAE / RMSE / MAPE / directional accuracy.

Backtest origins are 2026-01-30, 2026-02-27 and 2026-03-23 -- the last three
month-ends with 30 *observed* future trading days of USD/IRR (the rial series
ends 2026-05-04 while copper runs to 2026-07-31, so the canonical March/April/
May origins would not have actuals to score against).

Outputs: tables ``usd_backtest``, ``usd_forecast_<model>``, ``usd_importance``
and chart ``outputs/usd_live_forecast.png``.

Run with::

    .venv/Scripts/python src/predict_usd.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_usd import (  # noqa: E402
    FEATURE_COLS_USD,
    TARGET_COL_USD,
    build_usd_features,
)
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    evaluate_forecast,
    future_trading_days,
    store_forecast,
)

# Last three month-ends with >= 30 observed future USD/IRR trading days.
BACKTEST_ORIGINS = ["2026-01-30", "2026-02-27", "2026-03-23"]

RANDOM_STATE = 42


def make_models() -> dict[str, object]:
    """Instantiate the four model variants (same specs as the copper step)."""
    from sklearn.ensemble import RandomForestRegressor  # noqa: PLC0415
    from sklearn.linear_model import LinearRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    from xgboost import XGBRegressor  # noqa: PLC0415
    from lightgbm import LGBMRegressor  # noqa: PLC0415

    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(
            n_estimators=500, max_depth=10, min_samples_leaf=5,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=500, max_depth=-1, num_leaves=31, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, verbose=-1,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def recursive_forecast_usd(
    model, history_df: pd.DataFrame, future_idx: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Roll ``model`` forward over ``future_idx`` one day at a time.

    Same recursive protocol as the copper rollout in predict_baselines.py:
    each predicted rate is appended, price-derived features are recomputed
    from the extended series, and macro features are held at their last
    observed values (forward-filled).
    """
    hist = history_df.copy()
    preds: list[float] = []
    last_rate = float(hist["usd_price"].iloc[-1])
    for step_date in future_idx:
        hist[FEATURE_COLS_USD] = hist[FEATURE_COLS_USD].ffill()
        row = hist.iloc[[-1]]
        x = row[FEATURE_COLS_USD].values.reshape(1, -1)
        yhat_ret = float(model.predict(x)[0])  # predicted next-day log return
        yhat = last_rate * float(np.exp(yhat_ret))
        preds.append(yhat)
        last_rate = yhat
        hist.loc[step_date] = np.nan
        hist.loc[step_date, "usd_price"] = yhat
        recomputed = build_usd_features_from_rate(hist["usd_price"])
        cols = [c for c in recomputed.columns if c in hist.columns]
        hist.loc[step_date, cols] = recomputed.loc[step_date, cols]
        hist.loc[step_date, TARGET_COL_USD] = yhat_ret
    return pd.DataFrame({"price": preds}, index=future_idx)


def build_usd_features_from_rate(rate: pd.Series) -> pd.DataFrame:
    """Recompute the price-derived USD features on the extended rate series."""
    logp = np.log(rate)
    df = pd.DataFrame(index=rate.index)
    df["log_ret_1d"] = logp.diff()
    for w in (5, 20):
        df[f"ma_{w}d_dist"] = rate / rate.rolling(w).mean() - 1.0
    for lag in (1, 3, 5):
        df[f"log_delta_{lag}d"] = logp.diff(lag)
    df["log_ret_1d_lag5"] = df["log_ret_1d"].shift(5)
    return df


def run_backtest(models: dict, features_df: pd.DataFrame) -> pd.DataFrame:
    """Score every model (plus naive) on the rolling origins."""
    print("\n=== Backtest: USD/IRR models ===")
    rows: list[dict] = []
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        future_idx = features_df.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals yet")
            continue
        actual = features_df.loc[future_idx, "usd_price"]
        train = features_df.loc[:origin].iloc[:-1].dropna(
            subset=FEATURE_COLS_USD + [TARGET_COL_USD]
        )
        print(f"\n  Origin {origin.date()}: train rows {len(train)}")

        # Naive baseline: constant at the last observed rate.
        naive = pd.Series(
            features_df.loc[origin, "usd_price"], index=future_idx, dtype=float
        )
        m = evaluate_forecast(actual, naive, f"{'naive_last':<18} {origin.date()}")
        rows.append({"origin": origin_str, "model": "naive_last", **m})

        for name, model in models.items():
            model.fit(train[FEATURE_COLS_USD].values, train[TARGET_COL_USD].values)
            pred = recursive_forecast_usd(model, features_df.loc[:origin], future_idx)
            m = evaluate_forecast(actual, pred["price"], f"{name:<18} {origin.date()}")
            rows.append({"origin": origin_str, "model": name, **m})
    return pd.DataFrame(rows)


def run_live_forecast(models: dict, features_df: pd.DataFrame) -> None:
    """Fit on all data and forecast the next 30 trading days per model."""
    print("\n=== Live forecast: next 30 trading days ===")
    full = features_df.dropna(subset=FEATURE_COLS_USD + [TARGET_COL_USD])
    last_date = features_df.index[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last known USD/IRR day: {last_date.date()}, "
          f"rate {features_df['usd_price'].iloc[-1]:,.0f}")

    imp_rows: list[dict] = []
    for name, model in models.items():
        model.fit(full[FEATURE_COLS_USD].values, full[TARGET_COL_USD].values)
        pred = recursive_forecast_usd(model, features_df, future_idx)
        store_forecast(f"usd_forecast_{name}", pred, name)
        if hasattr(model, "feature_importances_"):
            for col, imp in zip(FEATURE_COLS_USD, model.feature_importances_):
                imp_rows.append({"model": name, "feature": col, "importance": float(imp)})
        elif hasattr(model, "named_steps"):
            est = model.named_steps.get(list(model.named_steps)[-1])
            if hasattr(est, "coef_"):
                coefs = np.abs(est.coef_).ravel()
                for col, imp in zip(FEATURE_COLS_USD, coefs / coefs.sum()):
                    imp_rows.append({"model": name, "feature": col, "importance": float(imp)})

    if imp_rows:
        import sqlite3  # noqa: PLC0415

        imp = pd.DataFrame(imp_rows)
        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS usd_importance")
            imp.to_sql("usd_importance", con, index=False)
        print(f"Stored feature importances -> table 'usd_importance' ({len(imp)} rows)")

    _plot_live(features_df, future_idx, models)


def _plot_live(features_df, future_idx, models: dict) -> None:
    """History tail + per-model live forecast paths, one panel."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from kronos_utils import OUTPUTS_DIR  # noqa: PLC0415

    import sqlite3  # noqa: PLC0415

    with sqlite3.connect(DB_PATH) as con:
        paths = {}
        for name in models:
            df = pd.read_sql_query(
                f"SELECT date, price FROM usd_forecast_{name}", con
            )
            df["date"] = pd.to_datetime(df["date"])
            paths[name] = df.set_index("date")["price"]

    tail = features_df.tail(120)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(tail.index, tail["usd_price"], color="black", lw=1.8, label="History")
    palette = ["#8c564b", "#2ca02c", "#d62728", "#ff7f0e"]
    for i, (name, path) in enumerate(paths.items()):
        ax.plot(path.index, path.values, ls="--", lw=1.4,
                color=palette[i % len(palette)], label=name)
    ax.set_title("USD/IRR live 30-day forecast, all models (from 2026-05-04)")
    ax.set_xlabel("Date")
    ax.set_ylabel("USD/IRR (rial)")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = OUTPUTS_DIR / "usd_live_forecast.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {out}")


def main() -> None:
    import sqlite3  # noqa: PLC0415

    print(f"Database: {DB_PATH}")
    features_df = build_usd_features()
    print(f"USD feature frame: {len(features_df)} rows, "
          f"{features_df.index.min().date()} -> {features_df.index.max().date()}")

    models = make_models()
    bt = run_backtest(models, features_df)
    if not bt.empty:
        print("\n=== Backtest summary (mean across origins) ===")
        agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]].mean().sort_values("MAE")
        print(agg.round(3).to_string())

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS usd_backtest")
            bt.to_sql("usd_backtest", con, index=False)
        print("Stored backtest detail -> table 'usd_backtest'")

    run_live_forecast(models, features_df)


if __name__ == "__main__":
    main()

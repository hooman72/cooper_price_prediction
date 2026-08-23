"""
predict_baselines.py
====================
Step 4c -- Classical ML models on engineered features, evaluated with the
same protocol as the Kronos steps.

Four models, chosen to span the classical tabular-regression space:

  * LinearRegression -- the interpretable linear benchmark.
  * RandomForest     -- bagged trees, robust to non-linearity.
  * XGBoost          -- gradient boosting, the strong tabular workhorse.
  * LightGBM         -- leaf-wise gradient boosting; my "one more best model"
                        pick -- it is SOTA-tier on tabular data, fast on CPU,
                        and reports feature importances.

Protocol (identical to predict_kronos.py so numbers are comparable):

  * Same three rolling origins (2026-03-31, 2026-04-30, 2026-05-29).
  * Each model is trained on all data strictly before the origin and predicts
    the next trading day's close (target_1d). The 30-day path is built
    recursively: predicted closes are appended and features recomputed, so
    the models see their own predictions -- exactly like Kronos' autoregressive
    rollout.
  * Scored on the 30 forecast closes with MAE / RMSE / MAPE / DirAcc.

Outputs: tables ``baselines_backtest`` and ``baselines_forecast``, plus the
fitted models' feature importances in ``baselines_importance``.

Run with::

    .venv/Scripts/python src/predict_baselines.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    evaluate_forecast,
    future_trading_days,
    load_copper,
    plot_forecast,
    store_forecast,
)

BACKTEST_ORIGINS = ["2026-03-31", "2026-04-30", "2026-05-29", "2026-06-30"]

RANDOM_STATE = 42


def make_models() -> dict[str, object]:
    """Instantiate the four model variants with modest, fixed hyperparameters."""
    from sklearn.ensemble import RandomForestRegressor  # noqa: PLC0415
    from sklearn.linear_model import LinearRegression  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    from xgboost import XGBRegressor  # noqa: PLC0415
    from lightgbm import LGBMRegressor  # noqa: PLC0415

    return {
        # LinearRegression needs scaled features or the recursive rollout
        # extrapolates to infinity on the moving-average distance columns.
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


def recursive_forecast(
    model,
    history_df: pd.DataFrame,
    future_idx: pd.DatetimeIndex,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Roll ``model`` forward over ``future_idx`` one day at a time.

    ``history_df`` is the feature frame up to (and including) the origin; each
    predicted close is appended and all features recomputed before the next
    step, mirroring Kronos' autoregressive rollout. ``feature_cols`` defaults
    to the module's FEATURE_COLS and can be overridden for comparisons that
    use a different feature set (e.g. src/compare_feature_sets.py).
    """
    from features import build_features  # noqa: PLC0415  (recomputes from close)

    if feature_cols is None:
        feature_cols = FEATURE_COLS
    hist = history_df.copy()
    preds: list[float] = []
    last_price = float(hist["close"].iloc[-1])
    for step_date in future_idx:
        # Macro features cannot be recomputed from close alone; hold them at
        # their last observed values (forward-fill) during the rollout.
        hist[feature_cols] = hist[feature_cols].ffill()
        row = hist.iloc[[-1]]
        x = row[feature_cols].values.reshape(1, -1)
        yhat_ret = float(model.predict(x)[0])
        yhat = last_price * (1.0 + yhat_ret)
        preds.append(yhat)
        last_price = yhat
        # Append the predicted day and recompute features on the extended series.
        hist.loc[step_date] = np.nan
        hist.loc[step_date, "close"] = yhat
        recomputed = build_features_from_close(hist["close"], hist.get("volume"))
        hist.loc[step_date, [c for c in recomputed.columns if c in hist.columns]] = (
            recomputed.loc[step_date, [c for c in recomputed.columns if c in hist.columns]]
        )
        hist.loc[step_date, TARGET_COL] = yhat_ret
    return pd.DataFrame({"price": preds}, index=future_idx)


def build_features_from_close(close: pd.Series, volume: pd.Series | None) -> pd.DataFrame:
    """
    Recompute the price-derived features for the last row of ``close``.

    A light re-derivation used inside the recursive rollout: rebuilds the
    full feature frame from the (extended) close series and returns only the
    row of the newest date. Macro columns (FRED US macro + fixed-income)
    cannot be recomputed from close alone and are held at their last observed
    values (forward-filled) by the caller. ``range_frac`` (intraday range)
    likewise cannot be recomputed from close alone and is forward-filled.
    """
    df = pd.DataFrame(index=close.index)
    df["ret_1d"] = close.pct_change()
    df["ret_5d"] = close.pct_change(5)
    ma20 = close.rolling(20).mean()
    df["ma_20d_dist"] = close / ma20 - 1.0
    df["vol_5d"] = df["ret_1d"].rolling(5).std() * np.sqrt(252)
    for lag in (1, 2, 3, 5):
        df[f"delta_{lag}d"] = close.diff(lag)
    sd20 = close.rolling(20).std()
    df["boll_pctb"] = (close - ma20) / (2.0 * sd20.replace(0.0, np.nan))
    return df


def run_backtest(models: dict, features_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score every model on the rolling origins; return tidy rows + forecasts."""
    print("\n=== Backtest: classical ML models ===")
    rows: list[dict] = []
    forecasts: dict[str, dict[str, pd.DataFrame]] = {}
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        future_idx = features_df.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals yet")
            continue
        actual = features_df.loc[future_idx, "close"]
        train = features_df.loc[:origin].iloc[:-1].dropna(subset=FEATURE_COLS + [TARGET_COL])
        print(f"\n  Origin {origin.date()}: train rows {len(train)}")

        for name, proto in models.items():
            model = proto  # each origin gets the same spec, freshly fitted
            model.fit(train[FEATURE_COLS].values, train[TARGET_COL].values)
            pred = recursive_forecast(model, features_df.loc[:origin], future_idx)
            m = evaluate_forecast(actual, pred["price"], f"{name:<18} {origin.date()}")
            rows.append({"origin": origin_str, "model": name, **m})
            forecasts.setdefault(name, {})[origin_str] = pred
    return pd.DataFrame(rows), forecasts


def run_live_forecast(models: dict, features_df: pd.DataFrame, copper: pd.DataFrame) -> None:
    """Fit on all data and forecast the next 30 trading days per model."""
    print("\n=== Live forecast: next 30 trading days ===")
    full = features_df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    last_date = features_df.index[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last known trading day: {last_date.date()}")

    imp_rows: list[dict] = []
    for name, model in models.items():
        model.fit(full[FEATURE_COLS].values, full[TARGET_COL].values)
        pred = recursive_forecast(model, features_df, future_idx)
        store_forecast(f"baseline_forecast_{name}", pred, name)
        plot_forecast(
            history=copper,
            pred=pred.assign(open=np.nan, high=np.nan, low=np.nan, volume=np.nan),
            title=f"{name} 30-day copper forecast (live)",
            filename=f"baseline_{name}_live_forecast.png",
        )
        if hasattr(model, "feature_importances_"):
            for col, imp in zip(FEATURE_COLS, model.feature_importances_):
                imp_rows.append({"model": name, "feature": col, "importance": float(imp)})
        elif hasattr(model, "coef_"):
            coefs = np.abs(model.coef_).ravel()
            for col, imp in zip(FEATURE_COLS, coefs / coefs.sum()):
                imp_rows.append({"model": name, "feature": col, "importance": float(imp)})
        elif hasattr(model, "named_steps"):
            est = model.named_steps.get(list(model.named_steps)[-1])
            if hasattr(est, "coef_"):
                coefs = np.abs(est.coef_).ravel()
                for col, imp in zip(FEATURE_COLS, coefs / coefs.sum()):
                    imp_rows.append({"model": name, "feature": col, "importance": float(imp)})

    if imp_rows:
        import sqlite3  # noqa: PLC0415

        imp = pd.DataFrame(imp_rows)
        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS baselines_importance")
            imp.to_sql("baselines_importance", con, index=False)
        print(f"Stored feature importances -> table 'baselines_importance' ({len(imp)} rows)")


def main() -> None:
    print(f"Database: {DB_PATH}")
    features_df = build_features()
    print(f"Feature frame: {len(features_df)} rows, {features_df.index.min().date()} -> "
          f"{features_df.index.max().date()}")
    copper = load_copper()
    models = make_models()

    bt, _ = run_backtest(models, features_df)
    if not bt.empty:
        print("\n=== Backtest summary (mean across origins) ===")
        agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]].mean()
        print(agg.round(3).to_string())

        import sqlite3  # noqa: PLC0415

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS baselines_backtest")
            bt.to_sql("baselines_backtest", con, index=False)
        print("Stored backtest detail -> table 'baselines_backtest'")

    run_live_forecast(models, features_df, copper)


if __name__ == "__main__":
    main()

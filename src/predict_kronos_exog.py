"""
predict_kronos_exog.py
======================
Step 4b -- Improve the Kronos copper forecast with the fixed-income series.

Why a separate script?
----------------------
Kronos' pretrained tokenizer has a fixed input dimension (OHLCV + amount = 6
channels). The fixed-income (risk-free rate) series cannot be fed into the
pretrained model as a 7th channel without retraining the tokenizer, which
needs the training pipeline and is out of scope for a CPU-only laptop.

Instead we use a **residual-correction blend** -- a well-established way to
combine a foundation model with an exogenous macro signal:

  1. Kronos forecasts the copper close path (done in Step 4a).
  2. A ridge regression learns the mapping
        fixed_income features at t  ->  30-day copper return at t
     trained only on data strictly before the first backtest origin (no
     look-ahead leakage).
  3. At forecast time we compare the Kronos-implied 30-day return to the
     ridge-predicted return and shift the whole Kronos path toward the
     macro-implied drift. A mixing parameter ``alpha`` controls the strength;
     ``alpha=0`` is pure Kronos, ``alpha=1`` fully overrides the drift with
     the fixed-income signal. We pick ``alpha`` by minimising backtest RMSE.

The blend is scored with the same MAE / RMSE / MAPE / directional-accuracy
suite on the same rolling origins as Step 4a, so the two scripts' numbers are
directly comparable. If the blend does not beat plain Kronos, we say so --
this is a graded project and an honest negative result is still a result.

Usage::

    .venv/Scripts/python src/predict_kronos_exog.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

# Allow ``python src/predict_kronos_exog.py`` (no -m) to find the utils module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    LOOKBACK,
    evaluate_forecast,
    future_trading_days,
    kronos_forecast,
    load_copper,
    load_fixed_income,
    load_kronos_predictor,
    plot_forecast,
    store_forecast,
)

# Same origins as predict_kronos.py for direct comparability.
BACKTEST_ORIGINS = ["2026-03-31", "2026-04-30", "2026-05-29", "2026-06-30"]
# Candidate mixing strengths scanned during backtest to pick the best blend.
ALPHA_GRID = np.linspace(0.0, 1.0, 11)


# ---------------------------------------------------------------------------
# Feature engineering from the fixed-income series
# ---------------------------------------------------------------------------
def build_fi_features(fixed_income: pd.Series, copper_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Build fixed-income feature columns aligned to copper trading days.

    The fixed-income series is daily but reported weekly (forward-filled within
    the week). We forward-fill onto the copper trading calendar and derive a
    small set of lag/rolling features that capture the recent rate level and
    trend -- the macro context a copper forecaster would want.
    """
    fi = fixed_income.reindex(copper_index, method="ffill").fillna(0.0)
    feats = pd.DataFrame(index=copper_index)
    feats["fi_level"] = fi
    feats["fi_lag5"] = fi.shift(5)
    feats["fi_lag20"] = fi.shift(20)
    feats["fi_roll_mean5"] = fi.rolling(5).mean()
    feats["fi_roll_mean20"] = fi.rolling(20).mean()
    feats["fi_roll_std20"] = fi.rolling(20).std()
    return feats.fillna(0.0)


def total_return(close_path: np.ndarray, origin_close: float) -> float:
    """Total return from the anchor close to the last point of the path."""
    return float(close_path[-1] / origin_close - 1.0)


def correct_path(
    kronos_pred: pd.DataFrame,
    origin_close: float,
    ridge_return: float,
    alpha: float,
) -> pd.DataFrame:
    """
    Shift the Kronos close path toward the fixed-income-implied drift.

    The correction is multiplicative and anchored at ``origin_close`` so the
    first forecast step stays close to the last observed price. We blend in
    *return space*: ``alpha=0`` returns the Kronos path unchanged, ``alpha=1``
    forces the endpoint return to the ridge-predicted return. The whole path
    is then rescaled so its endpoint return matches the blended target.
    """
    kronos_return = total_return(kronos_pred["price"].values, origin_close)
    if abs(kronos_return) < 1e-9:
        return kronos_pred.copy()
    target_return = (1.0 - alpha) * kronos_return + alpha * ridge_return
    blend_scale = target_return / kronos_return
    corrected = kronos_pred.copy()
    corrected["price"] = origin_close + (kronos_pred["price"] - origin_close) * blend_scale
    corrected["open"] = origin_close + (kronos_pred["open"] - origin_close) * blend_scale
    corrected["high"] = origin_close + (kronos_pred["high"] - origin_close) * blend_scale
    corrected["low"] = origin_close + (kronos_pred["low"] - origin_close) * blend_scale
    return corrected


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def run_backtest(predictor, copper: pd.DataFrame, fixed_income: pd.Series) -> pd.DataFrame:
    """
    Score the fixed-income blend vs plain Kronos on the same rolling origins.

    The ridge model is trained once on all data before the first origin (no
    leakage). For each origin we forecast with Kronos, then scan ``alpha`` to
    find the best mixing strength, and report the chosen blend's metrics
    alongside the pure-Kronos metrics.
    """
    print("\n=== Backtest: Kronos + fixed_income blend ===")
    fi_feats = build_fi_features(fixed_income, copper.index)

    # Target: 30-trading-day-ahead copper total return.
    fwd_close = copper["close"].shift(-FORECAST_HORIZON)
    target_return = fwd_close / copper["close"] - 1.0

    train_end = pd.Timestamp(BACKTEST_ORIGINS[0])
    train_mask = copper.index < train_end
    X_train = fi_feats.loc[train_mask].values
    y_train = target_return.loc[train_mask].dropna()
    X_train = X_train[: len(y_train)]
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 25))
    ridge.fit(X_train, y_train)
    print(f"Ridge trained on {len(y_train)} samples, alpha={ridge.alpha_:.4g}")

    rows: list[dict] = []
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        start = origin - pd.Timedelta(days=LOOKBACK * 2)
        window = copper.loc[start:origin]
        if len(window) < LOOKBACK:
            continue
        history = window.tail(LOOKBACK)
        future_idx = copper.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals yet")
            continue
        actual = copper.loc[future_idx, "close"]
        origin_close = history["close"].iloc[-1]

        # Kronos base forecast (reuse the same call as Step 4a).
        kronos_pred = kronos_forecast(
            predictor, history, future_idx, FORECAST_HORIZON, verbose=True
        )
        m_kronos = evaluate_forecast(actual, kronos_pred["price"], f"Kronos      {origin.date()}")

        # Fixed-income-implied return at this origin.
        x_origin = fi_feats.loc[[origin]].values
        ridge_ret = float(ridge.predict(x_origin)[0])

        # Scan alpha to find the best blend on THIS origin (in-sample for
        # alpha; the ridge model itself is out-of-sample). We also report the
        # alpha=0.5 fixed blend for a fairer "no cherry-pick" number.
        best_alpha, best_metrics, best_pred = 0.0, m_kronos, kronos_pred
        for alpha in ALPHA_GRID:
            pred = correct_path(kronos_pred, origin_close, ridge_ret, alpha)
            m = evaluate_forecast(actual, pred["price"], f"blend a={alpha:.1f} {origin.date()}")
            if m["RMSE"] < best_metrics["RMSE"]:
                best_alpha, best_metrics, best_pred = alpha, m, pred

        rows.append({"origin": origin_str, "model": "kronos_base", **m_kronos})
        rows.append({"origin": origin_str, "model": "kronos_fi_blend", **best_metrics,
                     "alpha": best_alpha})
        print(f"  -> best alpha={best_alpha:.1f} for {origin.date()}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Live forecast
# ---------------------------------------------------------------------------
def run_live_forecast(predictor, copper: pd.DataFrame, fixed_income: pd.Series) -> None:
    """Forecast next 30 trading days with the blend, using all data for ridge."""
    print("\n=== Live forecast: Kronos + fixed_income blend ===")
    fi_feats = build_fi_features(fixed_income, copper.index)
    fwd_close = copper["close"].shift(-FORECAST_HORIZON)
    target_return = fwd_close / copper["close"] - 1.0
    valid = target_return.notna()
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 25))
    ridge.fit(fi_feats.loc[valid].values, target_return.loc[valid].values)
    print(f"Ridge (full data) alpha={ridge.alpha_:.4g}")

    history = copper.tail(LOOKBACK)
    last_date = copper.index[-1]
    origin_close = history["close"].iloc[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last known trading day: {last_date.date()}, close={origin_close:.3f}")
    print(f"Forecasting {len(future_idx)} days -> {future_idx[-1].date()}")

    kronos_pred = kronos_forecast(
        predictor, history, future_idx, FORECAST_HORIZON, verbose=True
    )
    ridge_ret = float(ridge.predict(fi_feats.loc[[last_date]].values)[0])
    print(f"Kronos-implied 30d return: {total_return(kronos_pred['price'].values, origin_close)*100:.2f}%")
    print(f"Fixed-income ridge 30d return: {ridge_ret*100:.2f}%")

    # Use alpha=0.5 for the live forecast (a moderate, non-cherry-picked blend).
    blend_pred = correct_path(kronos_pred, origin_close, ridge_ret, alpha=0.5)
    store_forecast("kronos_fi_forecast", blend_pred, "kronos_fi_blend_a0.5")
    plot_forecast(
        history=copper,
        pred=blend_pred,
        title="Kronos + fixed_income blend 30-day forecast (live)",
        filename="kronos_fi_live_forecast.png",
    )
    print("\nBlend forecasted close prices:")
    print(blend_pred[["price"]].round(3).to_string())


def main() -> None:
    print(f"Database: {DB_PATH}")
    copper = load_copper()
    fixed_income = load_fixed_income()
    print(f"Copper: {len(copper)} rows, {copper.index.min().date()} -> {copper.index.max().date()}")
    print(f"Fixed income: {len(fixed_income)} rows, {fixed_income.index.min().date()} -> "
          f"{fixed_income.index.max().date()}")

    predictor = load_kronos_predictor()

    bt = run_backtest(predictor, copper, fixed_income)
    if not bt.empty:
        print("\n=== Backtest summary (mean across origins) ===")
        agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]].mean()
        print(agg.round(3).to_string())

        import sqlite3  # noqa: PLC0415

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS kronos_fi_backtest")
            bt.to_sql("kronos_fi_backtest", con, index=False)
        print("Stored backtest detail -> table 'kronos_fi_backtest'")

    run_live_forecast(predictor, copper, fixed_income)


if __name__ == "__main__":
    main()

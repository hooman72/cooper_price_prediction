"""
predict_kronos.py
=================
Step 4a -- Forecast copper futures with the Kronos foundation model.

Two things happen here:

  1. **Backtest** -- we score Kronos on horizons where the actual close is
     already known. For each of several rolling origins (each a recent
     trading day), the model is given the preceding ``LOOKBACK`` days and
     asked to forecast the next ``FORECAST_HORIZON`` trading days. We compare
     the predicted close against the real close and report MAE, RMSE, MAPE and
     directional accuracy. A naive last-price baseline is scored the same way,
     so we can see whether Kronos adds value over "no change".

  2. **Live forecast** -- the model is given the most recent ``LOOKBACK``
     trading days (ending 2026-07-31, the last day in the copper table) and
     forecasts the next ``FORECAST_HORIZON`` COMEX trading days. This is the
     "future price" we actually care about. Results go into the database table
     ``kronos_forecast`` and a chart under ``outputs/``.

Model: ``NeoQuasar/Kronos-base`` (102M params). Runs on CPU; each 30-step
forecast takes a few minutes on an i9.

Usage::

    .venv/Scripts/python src/predict_kronos.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow ``python src/predict_kronos.py`` (no -m) to find the utils module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    LOOKBACK,
    evaluate_forecast,
    future_trading_days,
    kronos_forecast,
    load_copper,
    load_kronos_predictor,
    plot_forecast,
    store_forecast,
)


# Rolling backtest origins: recent trading days spaced ~3 weeks apart so the
# horizons barely overlap and we get a spread of market regimes.
BACKTEST_ORIGINS = ["2026-03-31", "2026-04-30", "2026-05-29", "2026-06-30"]


def naive_baseline(last_close: float, y_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict 'tomorrow's close = today's close' for every horizon step."""
    return pd.DataFrame(
        {
            "open": last_close,
            "high": last_close,
            "low": last_close,
            "price": last_close,
            "volume": 0.0,
        },
        index=y_index,
    )


def run_backtest(predictor, copper: pd.DataFrame) -> pd.DataFrame:
    """
    Score Kronos vs the naive baseline on several rolling horizons.

    Returns a tidy DataFrame with one row per (origin, model) containing the
    full metric suite, which we print and also store in the database.
    """
    print("\n=== Backtest: Kronos-base vs naive baseline ===")
    rows: list[dict] = []
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        start = origin - pd.Timedelta(days=LOOKBACK * 2)  # generous window
        window = copper.loc[start:origin]
        if len(window) < LOOKBACK:
            print(f"  [skip {origin.date()}] only {len(window)} history rows")
            continue

        history = window.tail(LOOKBACK)
        future_idx = copper.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals yet")
            continue
        actual = copper.loc[future_idx, "close"]

        # --- Kronos ---
        pred = kronos_forecast(
            predictor, history, future_idx, FORECAST_HORIZON, verbose=True
        )
        m_kronos = evaluate_forecast(actual, pred["price"], f"Kronos {origin.date()}")

        # --- Naive baseline ---
        naive = naive_baseline(history["close"].iloc[-1], future_idx)
        m_naive = evaluate_forecast(actual, naive["price"], f"Naive  {origin.date()}")

        for tag, m in (("kronos_base", m_kronos), ("naive_last", m_naive)):
            rows.append({"origin": origin_str, "model": tag, **m})

    return pd.DataFrame(rows)


def run_live_forecast(predictor, copper: pd.DataFrame) -> None:
    """Forecast the next FORECAST_HORIZON trading days past the last known day."""
    print("\n=== Live forecast: next 30 trading days ===")
    history = copper.tail(LOOKBACK)
    last_date = copper.index[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last known trading day: {last_date.date()}")
    print(f"Forecasting {len(future_idx)} days -> {future_idx[-1].date()}")

    pred = kronos_forecast(
        predictor, history, future_idx, FORECAST_HORIZON, verbose=True
    )
    store_forecast("kronos_forecast", pred, "kronos_base")
    plot_forecast(
        history=copper,
        pred=pred,
        title="Kronos-base 30-day copper forecast (live)",
        filename="kronos_live_forecast.png",
    )
    print("\nForecasted close prices:")
    print(pred[["price"]].round(3).to_string())


def main() -> None:
    print(f"Database: {DB_PATH}")
    copper = load_copper()
    print(f"Copper series: {len(copper)} rows, {copper.index.min().date()} -> "
          f"{copper.index.max().date()}")

    predictor = load_kronos_predictor()

    bt = run_backtest(predictor, copper)
    if not bt.empty:
        # Aggregate across origins so we get one headline number per model.
        print("\n=== Backtest summary (mean across origins) ===")
        agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]].mean()
        print(agg.round(3).to_string())

        # Persist per-origin detail for the report.
        import sqlite3  # noqa: PLC0415

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS kronos_backtest")
            bt.to_sql("kronos_backtest", con, index=False)
        print("Stored backtest detail -> table 'kronos_backtest'")

    run_live_forecast(predictor, copper)


if __name__ == "__main__":
    main()

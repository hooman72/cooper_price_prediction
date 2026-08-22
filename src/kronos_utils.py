"""
kronos_utils.py
===============
Shared helpers for the Kronos forecasting steps (Steps 4a/4b).

This module centralises everything that ``predict_kronos.py`` and
``predict_kronos_exog.py`` both need, so the two scripts stay small and the
evaluation logic is guaranteed to be identical for both models:

  * loading the clean copper OHLCV series from the SQLite database,
  * loading the Kronos tokenizer + foundation model (weights cached in the
    default HuggingFace user cache),
  * generating future COMEX trading-day calendars for the forecast horizon,
  * running Kronos forecasts (thin wrapper around ``KronosPredictor``),
  * storing forecast tables back into the database (idempotently),
  * computing MAE / RMSE / MAPE evaluation metrics, and
  * plotting history + forecast charts.

The Kronos package itself is vendored under ``external/Kronos`` (MIT license)
and imported from there; it is NOT installed into the venv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths. Everything is resolved relative to this file (src/), so the scripts
# work from any working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "copper_market.db"
EXTERNAL_KRONOS = PROJECT_ROOT / "external" / "Kronos"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Make the vendored `model` package importable. Model weights are cached in
# the default HuggingFace user cache (~/.cache/huggingface).
if str(EXTERNAL_KRONOS) not in sys.path:
    sys.path.append(str(EXTERNAL_KRONOS))


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
TOKENIZER_NAME = "NeoQuasar/Kronos-Tokenizer-base"
MODEL_NAME = "NeoQuasar/Kronos-base"  # 102M params -- runs fine on CPU
MAX_CONTEXT = 512
LOOKBACK = 400          # history length fed to the model (matches the paper)
FORECAST_HORIZON = 30   # trading days ahead to predict
SAMPLING_TEMPERATURE = 1.0
SAMPLING_TOP_P = 0.9
# Kronos samples token paths stochastically; the predictor averages the
# sampled paths internally. Averaging 5 paths gives a much more stable
# forecast than a single sample at little extra CPU cost.
SAMPLE_COUNT = 5


def _connect():
    """Open a sqlite3 connection to the project database."""
    import sqlite3  # noqa: PLC0415

    return sqlite3.connect(DB_PATH)


def load_copper() -> pd.DataFrame:
    """Return the clean copper daily OHLCV series indexed by trading date."""
    query = """
        SELECT date, open, high, low, price AS close, volume
        FROM copper_futures_clean
        ORDER BY date
    """
    with _connect() as con:
        df = pd.read_sql_query(query, con)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def load_fixed_income() -> pd.Series:
    """Return the clean fixed-income weekly return series indexed by date."""
    with _connect() as con:
        df = pd.read_sql_query(
            "SELECT date, weekly_return FROM fixed_income_clean ORDER BY date", con
        )
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["weekly_return"]


def load_kronos_predictor(device: str = "cpu"):
    """Instantiate the Kronos-base predictor with locally cached weights."""
    from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: PLC0415

    print(f"Loading Kronos tokenizer {TOKENIZER_NAME} ...")
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"Loading Kronos model {MODEL_NAME} (~102M params, CPU) ...")
    model = Kronos.from_pretrained(MODEL_NAME)
    predictor = KronosPredictor(
        model, tokenizer, device=device, max_context=MAX_CONTEXT
    )
    return predictor


def future_trading_days(last_date: pd.Timestamp, n_days: int) -> pd.DatetimeIndex:
    """
    Generate the next ``n_days`` COMEX trading days after ``last_date``.

    Copper futures trade Monday-Friday except US federal holidays (plus Good
    Friday, which is not a US federal holiday but COMEX is closed). We reuse
    the ``holidays`` package already used in Step 2 so the calendar logic is
    consistent with the rest of the project.
    """
    import holidays  # noqa: PLC0415

    us_holidays = holidays.US()
    # Good Friday is an exchange closure but not a federal holiday.
    good_fridays = {
        d
        for y in range(last_date.year, last_date.year + 3)
        for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
        if _is_good_friday(d)
    }

    days: list[pd.Timestamp] = []
    cursor = last_date
    while len(days) < n_days:
        cursor = cursor + pd.Timedelta(days=1)
        if cursor.weekday() >= 5:  # Sat/Sun
            continue
        if cursor in us_holidays or cursor in good_fridays:
            continue
        days.append(cursor.normalize())
    return pd.DatetimeIndex(days)


def _is_good_friday(d: pd.Timestamp) -> bool:
    """True if ``d`` is Good Friday (Easter minus 2 days), Gregorian computus."""
    y = d.year
    a, b, c = y % 19, y // 100, y % 100
    d1, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d1 - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    easter = pd.Timestamp(year=y, month=month, day=day)
    return d == easter - pd.Timedelta(days=2)


def kronos_forecast(
    predictor,
    history: pd.DataFrame,
    y_timestamp: pd.DatetimeIndex,
    horizon: int,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Forecast the next ``horizon`` OHLCV bars given ``history``.

    Thin wrapper around ``KronosPredictor.predict`` that maps our column
    names onto Kronos' expected OHLCV(+amount) schema.
    """
    x_df = history[["open", "high", "low", "close", "volume"]].copy()
    pred = predictor.predict(
        df=x_df,
        x_timestamp=pd.Series(history.index),
        y_timestamp=pd.Series(y_timestamp),
        pred_len=horizon,
        T=SAMPLING_TEMPERATURE,
        top_p=SAMPLING_TOP_P,
        sample_count=SAMPLE_COUNT,
        verbose=verbose,
    )
    pred = pred.rename(columns={"close": "price"})
    pred.index = y_timestamp
    return pred[["open", "high", "low", "price", "volume"]]


def store_forecast(table: str, pred_df: pd.DataFrame, model_tag: str) -> None:
    """
    Write a forecast to the database, replacing any previous run (idempotent).

    The table is (re)created with the forecast dates as primary key plus an
    audit column recording which model variant produced it.
    """
    import sqlite3  # noqa: PLC0415

    out = pred_df.reset_index().rename(columns={"index": "date"})
    out["model"] = model_tag
    with sqlite3.connect(DB_PATH) as con:
        con.execute(f"DROP TABLE IF EXISTS {table}")
        out.to_sql(table, con, index=False)
    print(f"Stored {len(out)} forecast rows -> table {table!r} (model={model_tag})")


# ---------------------------------------------------------------------------
# Evaluation metrics (used identically for every model variant)
# ---------------------------------------------------------------------------
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(diff ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean(np.abs((y_true - np.asarray(y_pred)) / y_true)) * 100.0)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of horizon steps whose predicted sign of change matches reality."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    true_sign = np.sign(y_true[1:] - y_true[:-1])
    pred_sign = np.sign(y_pred[1:] - y_pred[:-1])
    return float(np.mean(true_sign == pred_sign) * 100.0)


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series, label: str) -> dict:
    """Compute the full metric suite and print a one-line score card."""
    metrics = {
        "MAE": mae(y_true.values, y_pred.values),
        "RMSE": rmse(y_true.values, y_pred.values),
        "MAPE_pct": mape(y_true.values, y_pred.values),
        "DirAcc_pct": directional_accuracy(y_true.values, y_pred.values),
    }
    print(
        f"  {label:<28} MAE {metrics['MAE']:8.3f} | RMSE {metrics['RMSE']:8.3f} "
        f"| MAPE {metrics['MAPE_pct']:6.2f}% | DirAcc {metrics['DirAcc_pct']:5.1f}%"
    )
    return metrics


def plot_forecast(
    history: pd.DataFrame,
    pred: pd.DataFrame,
    title: str,
    filename: str,
    actual: pd.Series | None = None,
) -> Path:
    """Save a history-tail + forecast chart under ``outputs/``."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    OUTPUTS_DIR.mkdir(exist_ok=True)
    tail = history.tail(120)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(tail.index, tail["close"], color="steelblue", label="History (last 120d)")
    if actual is not None:
        ax.plot(actual.index, actual.values, color="dimgray", label="Actual")
    ax.plot(pred.index, pred["price"], color="firebrick", linestyle="--",
            marker=".", label=f"Forecast ({title})")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Copper close (USD/lb)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = OUTPUTS_DIR / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {path}")
    return path

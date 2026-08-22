"""
fetch_fred_data.py
==================
Step 2f -- gather macro-economic series from the FRED API.

Copper prices react to the broader US macro cycle, so we pull five FRED series
that capture the main transmission channels (labor, monetary policy, inflation,
the dollar, and industrial demand). Each series is written verbatim to
``data/<SERIES_ID>.csv`` with columns ``observation_date, <SERIES_ID>`` -- the
same layout as the manually downloaded ``UNRATE.csv`` -- so a later
feature-engineering step can align them onto the copper trading calendar.

The script is idempotent: re-running overwrites each CSV in place, so the raw
files always reflect the latest FRED vintage. An API key is read from ``.env``
under the key ``fed_api_key``.

Series and rationale
--------------------
UNRATE     Unemployment Rate (Monthly, %)
           Copper is highly cyclical; rising unemployment signals contraction
           and lower copper demand.
FEDFUNDS   Federal Funds Effective Rate (Monthly, %)
           Monetary-policy stance; hikes strengthen the USD and raise carrying
           costs, pressuring dollar-denominated copper.
CPIAUCSL   CPI All Urban Consumers, All Items (Monthly, Index 1982-84=100)
           Copper is a classic inflation hedge; the YoY change of this index is
           the headline US inflation rate.
DTWEXBGS   Trade-Weighted Broad US Dollar Index (Daily, Index Jan 2006=100)
           Copper is USD-denominated; a stronger trade-weighted dollar raises
           copper's cost in other currencies and dampens global demand.
INDPRO     Industrial Production Index (Monthly, Index 2017=100)
           Copper's primary demand driver is physical industrial activity
           (construction, wiring, electronics, machinery).

Run with::

    python src/fetch_fred_data.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data"
ENV_PATH = PROJECT_ROOT / ".env"

# FRED series to fetch. Order is kept stable for reproducible output summaries.
SERIES: list[str] = ["UNRATE", "FEDFUNDS", "CPIAUCSL", "DTWEXBGS", "INDPRO"]

FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_META_URL = "https://api.stlouisfed.org/fred/series"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_api_key() -> str:
    """Read the FRED API key from ``.env`` (key name ``fed_api_key``)."""
    if not ENV_PATH.exists():
        raise FileNotFoundError(f".env not found at {ENV_PATH}")
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("fed_api_key="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if not value:
                raise ValueError("fed_api_key is set but empty in .env")
            return value
    raise KeyError("fed_api_key not found in .env")


def _fred_get(url: str) -> dict:
    """GET a FRED JSON endpoint and return the parsed payload."""
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_series(series_id: str, api_key: str) -> tuple[pd.DataFrame, dict]:
    """Fetch one FRED series.

    Returns a tuple of (observations DataFrame, metadata dict). The DataFrame
    has columns ``observation_date`` (datetime64) and ``<series_id>`` (float,
    NaN where FRED reports a missing value as ``"."``).
    """
    meta = _fred_get(
        f"{FRED_META_URL}?series_id={series_id}&api_key={api_key}&file_type=json"
    )["seriess"][0]

    payload = _fred_get(
        f"{FRED_OBS_URL}?series_id={series_id}&api_key={api_key}&file_type=json"
    )

    rows = []
    for obs in payload["observations"]:
        value = obs["value"]
        rows.append(
            {
                "observation_date": obs["date"],
                series_id: float("nan") if value == "." else float(value),
            }
        )

    df = pd.DataFrame(rows, columns=["observation_date", series_id])
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    return df, meta


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    api_key = _load_api_key()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {len(SERIES)} FRED series into {RAW_DIR}/ ...\n")
    print(f"{'series':10} {'freq':8} {'units':22} {'rows':>7}  {'range':25} title")
    print("-" * 95)

    for sid in SERIES:
        df, meta = fetch_series(sid, api_key)
        out_path = RAW_DIR / f"{sid}.csv"
        # Write with the date as ISO YYYY-MM-DD to match the UNRATE.csv layout.
        df.to_csv(out_path, index=False, date_format="%Y-%m-%d")

        n_valid = df[sid].notna().sum()
        first = df["observation_date"].min().date()
        last = df["observation_date"].max().date()
        print(
            f"{sid:10} {meta['frequency']:8} {meta['units']:22} {len(df):>7}  "
            f"{str(first)} -> {str(last):<14} {meta['title']}"
        )

    print(f"\nDone. {len(SERIES)} CSV files written to {RAW_DIR}/")


if __name__ == "__main__":
    main()

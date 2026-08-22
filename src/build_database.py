"""
build_database.py
=================
Step 1 of the copper-price prediction project.

Reads the raw source files (copper futures, USD-to-IRR exchange rate, and the
fixed-income / risk-free weekly return series), cleans them, merges the files
that cover overlapping date ranges, and writes everything into a single SQLite
database at ``data/copper_market.db``. Five US macro series fetched from the
FRED API (see ``fetch_fred_data.py``) are loaded into ``fred_<series>`` tables
alongside the three original sources.

The script is idempotent: running it again drops and recreates the tables, so
the database always reflects the current raw inputs.

Run with::

    python src/build_database.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data"
DB_PATH = RAW_DIR / "copper_market.db"

COPPER_FILE_1 = RAW_DIR / "Copper Futures Historical Data2001to2020.csv"
COPPER_FILE_2 = RAW_DIR / "Copper Futures Historical Data2020to2026.csv"
USD_FILE_1 = RAW_DIR / "usd_price_2001to2025.xlsx"
USD_FILE_2 = RAW_DIR / "usd_price_2011to2026.xlsx"
FIXED_INCOME_FILE = RAW_DIR / "fixed_income_historical.csv"

# FRED macro series (fetched by src/fetch_fred_data.py). Each CSV has columns
# observation_date, <SERIES_ID>. Loaded into a table named fred_<series_id>.
FRED_SERIES: list[str] = ["UNRATE", "FEDFUNDS", "CPIAUCSL", "DTWEXBGS", "INDPRO"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _parse_volume(value: object) -> float | None:
    """Convert a volume string such as ``"14.63K"`` or ``""`` into a float.

    The raw copper files store volume with a ``K`` suffix (thousands) and use
    an empty string for missing values. Returns ``None`` for missing/unknown
    volume so that SQLite stores NULL rather than a misleading 0.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    multiplier = 1.0
    if text.endswith("K"):
        multiplier = 1_000.0
        text = text[:-1]
    elif text.endswith("M"):
        multiplier = 1_000_000.0
        text = text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return None


def _parse_percent(value: object) -> float | None:
    """Strip the trailing ``%`` from a change-percent column and return a float."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().rstrip("%")
    if text == "" or text.lower() == "nan":
        return None
    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_copper() -> pd.DataFrame:
    """Load and merge the two copper-futures CSV files.

    Both files share the same schema and their overlap (Jan-Oct 2020) is
    consistent, so we simply concatenate and drop duplicate dates, keeping the
    last occurrence (i.e. the more recent file wins on any tie).
    """
    frames = [
        pd.read_csv(COPPER_FILE_1),
        pd.read_csv(COPPER_FILE_2),
    ]
    df = pd.concat(frames, ignore_index=True)

    df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y").dt.normalize()
    df["price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["open"] = pd.to_numeric(df["Open"], errors="coerce")
    df["high"] = pd.to_numeric(df["High"], errors="coerce")
    df["low"] = pd.to_numeric(df["Low"], errors="coerce")
    df["volume"] = df["Vol."].apply(_parse_volume)
    df["change_pct"] = df["Change %"].apply(_parse_percent)

    df = (
        df[["date", "price", "open", "high", "low", "volume", "change_pct"]]
        .dropna(subset=["date", "price"])
        .drop_duplicates(subset="date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df


def load_usd() -> pd.DataFrame:
    """Load and merge the two USD/IRR exchange-rate files.

    The two files come from slightly different sources, so values on shared
    dates disagree by a small margin (mean ~2,260 IRR). We resolve the overlap
    by trusting ``usd_price_2001to2025.xlsx`` (it carries the Persian calendar
    date and a longer history) up to its last date, then appending the extra
    rows that only appear in ``usd_price_2011to2026.xlsx``.

    ``persian_date`` is kept when available and set to NULL otherwise.
    """
    u1 = pd.read_excel(USD_FILE_1)
    u1.columns = ["date", "persian_date", "usd_price"]
    u1["date"] = pd.to_datetime(u1["date"], errors="coerce").dt.normalize()

    u2 = pd.read_excel(USD_FILE_2)
    u2.columns = ["idx", "date", "usd_price"]
    u2["date"] = pd.to_datetime(u2["date"], errors="coerce").dt.normalize()
    u2["persian_date"] = pd.NA

    # Rows from u2 that fall *after* the last date covered by u1.
    u1_last_date = u1["date"].max()
    u2_extra = u2[u2["date"] > u1_last_date].copy()

    merged = pd.concat([u1, u2_extra[["date", "persian_date", "usd_price"]]], ignore_index=True)
    merged["usd_price"] = pd.to_numeric(merged["usd_price"], errors="coerce")
    merged = (
        merged.dropna(subset=["date", "usd_price"])
        .drop_duplicates(subset="date", keep="first")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return merged


def load_fixed_income() -> pd.DataFrame:
    """Load the risk-free / fixed-income weekly return series.

    The file is already clean (daily rows, no missing values). We only rename
    the column for SQL friendliness.
    """
    df = pd.read_csv(FIXED_INCOME_FILE)
    df["date"] = pd.to_datetime(df["datetime"], errors="coerce").dt.normalize()
    df["weekly_return"] = pd.to_numeric(df["fixed_income_weekly_return"], errors="coerce")
    df = (
        df[["date", "weekly_return"]]
        .dropna(subset=["date", "weekly_return"])
        .drop_duplicates(subset="date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df


def load_fred_series(series_id: str) -> pd.DataFrame:
    """Load one FRED macro series from ``data/<series_id>.csv``.

    The CSVs are written verbatim by ``fetch_fred_data.py`` with columns
    ``observation_date, <series_id>``. We normalise to ``date`` / ``value``
    so every FRED table shares the same two-column layout regardless of the
    underlying series (rate, index, percent). FRED marks missing observations
    as ``"."``; ``fetch_fred_data.py`` already converts those to NaN, so rows
    with no value are dropped here.
    """
    path = RAW_DIR / f"{series_id}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/fetch_fred_data.py` first."
        )
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["observation_date"], errors="coerce").dt.normalize()
    df["value"] = pd.to_numeric(df[series_id], errors="coerce")
    df = (
        df[["date", "value"]]
        .dropna(subset=["date", "value"])
        .drop_duplicates(subset="date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df


# ---------------------------------------------------------------------------
# Database writer
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS copper_futures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date        TEXT    NOT NULL UNIQUE,
    price       REAL    NOT NULL,
    open        REAL,
    high        REAL,
    low         REAL,
    volume      REAL,
    change_pct  REAL
);

CREATE TABLE IF NOT EXISTS usd_irr (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    date         TEXT    NOT NULL UNIQUE,
    persian_date TEXT,
    usd_price    REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS fixed_income (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    date          TEXT    NOT NULL UNIQUE,
    weekly_return REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS fred_unrate (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fred_fedfunds (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fred_cpiaucsl (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fred_dtwexbgs (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fred_indpro (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_copper_date   ON copper_futures(date);
CREATE INDEX IF NOT EXISTS idx_usd_date      ON usd_irr(date);
CREATE INDEX IF NOT EXISTS idx_fi_date       ON fixed_income(date);
CREATE INDEX IF NOT EXISTS idx_fred_unrate_date     ON fred_unrate(date);
CREATE INDEX IF NOT EXISTS idx_fred_fedfunds_date   ON fred_fedfunds(date);
CREATE INDEX IF NOT EXISTS idx_fred_cpiaucsl_date   ON fred_cpiaucsl(date);
CREATE INDEX IF NOT EXISTS idx_fred_dtwexbgs_date   ON fred_dtwexbgs(date);
CREATE INDEX IF NOT EXISTS idx_fred_indpro_date     ON fred_indpro(date);
"""


def write_to_sqlite(
    copper: pd.DataFrame,
    usd: pd.DataFrame,
    fi: pd.DataFrame,
    fred: dict[str, pd.DataFrame],
) -> None:
    """Create the database (replacing any existing file) and insert the data."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)

        copper.to_sql(
            "copper_futures", conn,
            if_exists="append", index=False,
            chunksize=500,
        )
        usd.to_sql(
            "usd_irr", conn,
            if_exists="append", index=False,
            chunksize=500,
        )
        fi.to_sql(
            "fixed_income", conn,
            if_exists="append", index=False,
            chunksize=500,
        )
        for series_id, series_df in fred.items():
            series_df.to_sql(
                f"fred_{series_id.lower()}", conn,
                if_exists="append", index=False,
                chunksize=500,
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Building database at {DB_PATH} ...")

    print("  loading copper futures ...")
    copper = load_copper()
    print(f"    rows: {len(copper):,}  range: {copper['date'].min().date()} .. {copper['date'].max().date()}")

    print("  loading USD/IRR ...")
    usd = load_usd()
    print(f"    rows: {len(usd):,}  range: {usd['date'].min().date()} .. {usd['date'].max().date()}")

    print("  loading fixed income ...")
    fi = load_fixed_income()
    print(f"    rows: {len(fi):,}  range: {fi['date'].min().date()} .. {fi['date'].max().date()}")

    fred: dict[str, pd.DataFrame] = {}
    for sid in FRED_SERIES:
        print(f"  loading FRED {sid} ...")
        s = load_fred_series(sid)
        print(f"    rows: {len(s):,}  range: {s['date'].min().date()} .. {s['date'].max().date()}")
        fred[sid] = s

    print("  writing SQLite tables ...")
    write_to_sqlite(copper, usd, fi, fred)

    size_kb = DB_PATH.stat().st_size / 1024
    print(f"Done. Database size: {size_kb:,.1f} KB")


if __name__ == "__main__":
    main()
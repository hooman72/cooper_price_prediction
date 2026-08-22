"""
add_macro_tables.py
===================
Step 1 supplement -- add the five FRED macro tables to an *existing*
``data/copper_market.db`` without rebuilding it.

``build_database.py`` recreates the whole database from raw sources, which also
wipes every downstream table (``*_clean``, ``modeling_features``, backtests,
forecasts). Until the full pipeline is re-run end-to-end, this script applies
the same FRED schema and loaders to the live database in place:

* uses ``CREATE TABLE IF NOT EXISTS`` / ``CREATE INDEX IF NOT EXISTS``, then
  ``DELETE FROM`` the five tables before inserting, so re-running is safe;
* all other tables are left untouched.

The table definitions are imported from ``build_database`` (single source of
truth for schema and loaders), so the two paths can never drift apart.

Run with::

    python src/add_macro_tables.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# Allow running both as `python src/add_macro_tables.py` and from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_database import (  # noqa: E402
    DB_PATH,
    FRED_SERIES,
    load_fred_series,
)

# ---------------------------------------------------------------------------
# Schema for the FRED tables (mirrors the block inside build_database.SCHEMA)
# ---------------------------------------------------------------------------
FRED_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS fred_{slug} (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    date  TEXT NOT NULL UNIQUE,
    value REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fred_{slug}_date ON fred_{slug}(date);
"""


def add_macro_tables() -> None:
    """Create the five fred_* tables (if missing) and (re)populate them."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"{DB_PATH} not found. Run `python src/build_database.py` first."
        )

    conn = sqlite3.connect(DB_PATH)
    try:
        for sid in FRED_SERIES:
            slug = sid.lower()
            print(f"  FRED {sid:9} -> table fred_{slug}")
            df = load_fred_series(sid)

            conn.executescript(FRED_TABLE_DDL.format(slug=slug))
            # Idempotent re-run: replace this table's rows only.
            conn.execute(f"DELETE FROM fred_{slug}")
            df.to_sql(
                f"fred_{slug}", conn,
                if_exists="append", index=False,
                chunksize=500,
            )
            conn.commit()

            n = conn.execute(f"SELECT COUNT(*) FROM fred_{slug}").fetchone()[0]
            print(f"    rows written: {n:,}  range: {df['date'].min().date()} .. {df['date'].max().date()}")
    finally:
        conn.close()


def main() -> None:
    print(f"Adding FRED macro tables to {DB_PATH} ...")
    add_macro_tables()
    print("Done. All other tables were left untouched.")


if __name__ == "__main__":
    main()

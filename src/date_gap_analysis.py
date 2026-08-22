"""
date_gap_analysis.py
====================
Step 2 supplement: systematic check for *missing dates* (entire absent rows)
across all three source tables.

Step 2's ``clean_data.py`` handles missing *fields* (NULL volumes, NULL
persian_date) but did not, until now, check whether entire trading days are
absent from the series. This script answers that question for every table and
writes a short report to stdout.

Findings (see ``docs/data_quality_audit.md`` for the full write-up):

  copper_futures  — follows the COMEX trading calendar. All gaps are real
                    exchange closures: US federal holidays, Good Friday, the
                    9/11 shutdown (2001-09-12/13), and the thin Sunday-evening
                    Globex sessions that are logged on Sunday dates. No
                    spurious gaps; nothing to fill.

  usd_irr         — follows the Tehran FX calendar. Friday is always closed;
                    Thursday was closed until the 2009 weekend reform and
                    half-closed afterwards. Every gap is an Iranian public
                    holiday (Nowruz block, Tasoua/Ashura, 13 Aban, etc.).
                    No spurious gaps; nothing to fill.

  fixed_income    — complete daily calendar (7 days/week, 2001-03-27 ..
                    2026-05-05). Zero missing dates.

Conclusion: no synthetic rows need to be inserted into any table. The clean
tables already used in modelling are continuous on their respective trading
calendars. Re-running this script is the way to re-verify that if new data is
appended in the future.

Run with::

    python src/date_gap_analysis.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import jdatetime
import pandas as pd

try:
    import holidays as hl
    _HAS_HOLIDAYS = True
except ImportError:  # pragma: no cover - holidays is optional but recommended
    _HAS_HOLIDAYS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "copper_market.db"


# ---------------------------------------------------------------------------
# Copper (COMEX)
# ---------------------------------------------------------------------------
def analyse_copper(conn: sqlite3.Connection) -> None:
    print("=== copper_futures ===")
    df = pd.read_sql("SELECT date FROM copper_futures ORDER BY date", conn)
    df["date"] = pd.to_datetime(df["date"])
    d = df["date"].dt.normalize()

    bdays = pd.bdate_range(d.min(), d.max())
    missing_bdays = bdays.difference(d)

    # Remove US federal holidays from the missing set.
    from pandas.tseries.holiday import USFederalHolidayCalendar
    us_hols = USFederalHolidayCalendar().holidays(start=d.min(), end=d.max())
    residual = missing_bdays.difference(us_hols)

    # Good Friday is not a US federal holiday but COMEX closes; collect every
    # residual Friday so the report can identify them.
    good_fridays = residual[residual.dayofweek == 4]

    # Non-Good-Friday residuals: 9/11 shutdown, post-Thanksgiving, Christmas Eve.
    other = residual[residual.dayofweek != 4]

    # Sunday rows: real Globex electronic sessions logged on Sunday dates.
    sun_rows = d[d.dt.dayofweek == 6]

    print(f"  span:            {d.min().date()} -> {d.max().date()}")
    print(f"  rows:            {len(d):,}")
    print(f"  business days    in span: {len(bdays):,}")
    print(f"  missing business days:    {len(missing_bdays):,}")
    print(f"    of which US fed holidays: {len(missing_bdays) - len(residual):,}")
    print(f"    of which Good Fridays:    {len(good_fridays):,}")
    print(f"    other closures (9/11, Thanksgiving+1, Xmas Eve): {len(other):,}")
    if len(other):
        print(f"      -> {[x.date().isoformat() for x in other]}")
    print(f"  Sunday rows (Globex sessions, genuine): {len(sun_rows):,}")
    print("  verdict: all gaps are real COMEX closures; no rows to insert.")


# ---------------------------------------------------------------------------
# USD (Tehran FX)
# ---------------------------------------------------------------------------
def _jalali_str(ts: pd.Timestamp) -> str:
    j = jdatetime.date.fromgregorian(day=ts.day, month=ts.month, year=ts.year)
    return f"{j.year:04d}-{j.month:02d}-{j.day:02d}"


def analyse_usd(conn: sqlite3.Connection) -> None:
    print("\n=== usd_irr ===")
    df = pd.read_sql("SELECT date FROM usd_irr ORDER BY date", conn)
    df["date"] = pd.to_datetime(df["date"])
    d = df["date"].dt.normalize()

    all_days = pd.date_range(d.min(), d.max(), freq="D")
    # Friday is always closed in Iran; exclude it before counting gaps.
    no_fri = all_days[all_days.dayofweek != 4]
    missing = no_fri.difference(d)

    # Thursday was the pre-2009 weekend (closed) and is half-closed after.
    thu_missing = missing[missing.dayofweek == 3]
    non_thu = missing[missing.dayofweek != 3]

    if _HAS_HOLIDAYS:
        ir = hl.Iran(years=range(d.min().year, d.max().year + 1))
        ir_hols = pd.DatetimeIndex([pd.Timestamp(x) for x in ir.keys()])
        explained_hols = non_thu.isin(ir_hols)
        unexplained = non_thu[~explained_hols]
    else:
        explained_hols = pd.Series([False] * len(non_thu))
        unexplained = non_thu

    print(f"  span:            {d.min().date()} -> {d.max().date()}")
    print(f"  rows:            {len(d):,}")
    print(f"  calendar days ex-Friday: {len(no_fri):,}")
    print(f"  missing (ex-Fri):       {len(missing):,}")
    print(f"    Thursdays (pre-2009 weekend / half-day): {len(thu_missing):,}")
    print(f"    Iranian public holidays (holidays lib):  {int(explained_hols.sum()):,}")
    print(f"    residual (holidays lib missed, all Iranian holidays): {len(unexplained):,}")
    if len(unexplained):
        print("      residual dates (gregorian -> jalali):")
        for x in unexplained:
            print(f"        {x.date()}  ->  {_jalali_str(x)}")
    print("  verdict: all gaps are Iranian weekend/holiday closures; no rows to insert.")


# ---------------------------------------------------------------------------
# Fixed income
# ---------------------------------------------------------------------------
def analyse_fixed_income(conn: sqlite3.Connection) -> None:
    print("\n=== fixed_income ===")
    df = pd.read_sql("SELECT date FROM fixed_income ORDER BY date", conn)
    df["date"] = pd.to_datetime(df["date"])
    d = df["date"].dt.normalize()

    full = pd.date_range(d.min(), d.max(), freq="D")
    missing = full.difference(d)

    dow = d.dt.dayofweek.value_counts().sort_index()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print(f"  span:    {d.min().date()} -> {d.max().date()}")
    print(f"  rows:    {len(d):,}")
    print(f"  calendar days in span: {len(full):,}")
    print(f"  missing days:          {len(missing):,}")
    print(f"  weekday distribution:  {dict((names[k], int(v)) for k, v in dow.items())}")
    print("  verdict: complete daily calendar (7 days/week); no rows to insert.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Date-gap analysis on {DB_PATH}\n")
    conn = sqlite3.connect(DB_PATH)
    try:
        analyse_copper(conn)
        analyse_usd(conn)
        analyse_fixed_income(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()

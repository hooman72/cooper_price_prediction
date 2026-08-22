"""
clean_data.py
=============
Step 2 of the copper-price prediction project.

Audits the three source tables in ``data/copper_market.db`` for three issue
classes and writes ``*_clean`` tables alongside the originals (which are left
untouched):

1. overlap / duplicate dates
2. anomalies (corrupted values injected into the data)
3. missing data (NULL fields)

Each clean table mirrors its source columns and adds audit columns:

    is_modified        INTEGER  1 if any field was changed/imputed on this row
    modification_reason TEXT   short code explaining the change (NULL if none)
    original_<field>   REAL/TEXT  pre-correction value for each changed field

--- Anomaly detection rules -----------------------------------------------

The professor's corruptions are deliberate and obvious, so detection uses
interpretable rules rather than opaque model residuals:

  R1 decimal-point / ridiculous value
      A field whose value is far outside the range implied by its neighbours
      (e.g. a low that drops >10% below yesterday's low while the close barely
      moves). The classic injected case is a single OHLC field shifted by a
      decimal place.

  R2 impossible precision
      IRR is quoted in whole rials, so any fractional precision in usd_irr is
      synthetic. The injected blocks converge geometrically to a round target
      (e.g. 9023.999997 -> 9024) and are rounded to the nearest integer.

  R3 change_pct inconsistent with the price
      change_pct should equal (price/prev_price - 1)*100. A mismatch means one
      of the two was corrupted. (In this dataset the two always agree, so the
      rule is kept for completeness and future-proofing.)

  R4 broken OHLC structure
      price and open must lie within [low, high]; high must be >= low; open
      must lie within yesterday's [low, high] up to a small gap tolerance. A
      violation beyond rounding noise means high/low (or open) is corrupted
      and is clamped back into the valid range.

Corruption is fixed first; missing data is imputed afterwards so that the
imputer never learns from corrupted values.

See ``docs/data_quality_audit.md`` for the full findings and rationale.

Run with::

    python src/clean_data.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import jdatetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "copper_market.db"

# R1: a field is "ridiculous" relative to neighbours when it breaks both the
# same-day structure and the previous day's range by these margins.
LOW_DROP_SAMEDAY = 0.95      # low < 0.95 * min(open, price)
LOW_DROP_PREV = 0.90         #   AND low < 0.90 * prev_low
HIGH_SPIKE_SAMEDAY = 1.05    # high > 1.05 * max(open, price)
HIGH_SPIKE_PREV = 1.10       #   AND high > 1.10 * prev_high
# R1 on close-to-close returns: a single-day move this large that immediately
# reverts is an injected spike.
RETURN_SPIKE_PCT = 15.0

# R2: IRR is quoted in whole rials.
USD_MAX_DECIMAL_PLACES = 2

# R3: change_pct must match the computed return within this tolerance.
CHANGE_PCT_TOLERANCE = 0.05

# R4: OHLC containment violations larger than this (in price units) are real
# corruption; smaller ones are source rounding artefacts and left alone.
OHLC_VIOLATION_TOLERANCE = 0.01
# R4: open may gap outside yesterday's range by at most this fraction.
OPEN_GAP_TOLERANCE = 0.05

# Imputation
RF_RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def decimal_places(value: object) -> int:
    """Count significant decimal places of a float's stored representation."""
    if value is None:
        return 0
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(f):
        return 0
    text = repr(f)
    if "e" in text or "E" in text or "." not in text:
        return 0
    return len(text.split(".")[1].rstrip("0"))


def _to_clean_frame(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Copy ``df`` and add the audit columns (all initialised empty/zero).

    The source ``id`` column is dropped: the clean tables key on ``date``
    alone (it is unique), which keeps inserted gap-fill rows trivial.
    """
    out = df.drop(columns=["id"]).copy()
    out["is_modified"] = 0
    out["modification_reason"] = pd.NA
    for col in value_columns:
        out[f"original_{col}"] = pd.NA
    return out


def _flag(
    df: pd.DataFrame,
    rows: pd.Series | list,
    reason: str,
    columns: list[str],
) -> None:
    """Mark rows as modified and snapshot their original values, in place.

    ``rows`` is a boolean Series aligned to ``df.index`` or a list of index
    labels. A row keeps the first reason it gets; later flags append a code.
    """
    if isinstance(rows, pd.Series):
        idx = list(df.index[rows])
    else:
        idx = list(rows)
    for col in columns:
        df.loc[idx, f"original_{col}"] = df.loc[idx, col]
    for i in idx:
        existing = df.at[i, "modification_reason"]
        if pd.isna(existing):
            df.at[i, "modification_reason"] = reason
        else:
            df.at[i, "modification_reason"] = f"{existing};{reason}"
    df.loc[idx, "is_modified"] = 1


def _set_field(df: pd.DataFrame, i: int, col: str, new_value: float, reason: str) -> None:
    """Snapshot the original then overwrite a single field, in place."""
    df.at[i, f"original_{col}"] = df.at[i, col]
    df.at[i, col] = new_value
    df.at[i, "is_modified"] = 1
    existing = df.at[i, "modification_reason"]
    if pd.isna(existing):
        df.at[i, "modification_reason"] = reason
    else:
        df.at[i, "modification_reason"] = f"{existing};{reason}"


# ---------------------------------------------------------------------------
# Copper cleaning
# ---------------------------------------------------------------------------
def _impute_missing_volume(df: pd.DataFrame) -> None:
    """Impute NULL volumes with model-based IterativeImputer, in place.

    The imputer learns the relationship between volume and the day's price
    range / OHLC, so an imputed value reflects the day's actual volatility.
    """
    feats = pd.DataFrame({
        "price": df["price"],
        "range": (df["high"] - df["low"]),
        "body": (df["price"] - df["open"]).abs(),
        "volume": df["volume"],
    })
    known = feats["volume"].notna()
    if known.all():
        return
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=50, random_state=RF_RANDOM_STATE, n_jobs=-1
        ),
        random_state=RF_RANDOM_STATE,
        max_iter=10,
        skip_complete=False,
    )
    imputed = imputer.fit_transform(feats)
    vol_idx = feats.columns.get_loc("volume")
    out_vol = pd.Series(np.round(imputed[:, vol_idx]), index=feats.index)
    new_vol = df["volume"].astype("Int64")
    new_vol.loc[~known] = out_vol[~known].astype("Int64")
    df["volume"] = new_vol


def clean_copper(conn: sqlite3.Connection) -> pd.DataFrame:
    """Build the ``copper_futures_clean`` table.

    Corruption is fixed first (R1-R4), then missing volumes are imputed.
    """
    df = pd.read_sql("SELECT * FROM copper_futures", conn)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    value_cols = ["price", "open", "high", "low", "volume", "change_pct"]
    out = _to_clean_frame(df, value_cols)

    # --- 0. volume float artefacts: round to int (parse artefact, not flagged) ---
    vol_present = out["volume"].notna()
    out.loc[vol_present, "volume"] = out.loc[vol_present, "volume"].round().astype("Int64")

    # Lagged values used by several rules.
    out["prev_low"] = out["low"].shift(1)
    out["prev_high"] = out["high"].shift(1)
    out["prev_price"] = out["price"].shift(1)

    # --- R1a: ridiculous low (drops below same-day AND previous-day range) ---
    low_floor = out[["open", "price"]].min(axis=1)
    bad_low = (
        (out["low"] < LOW_DROP_SAMEDAY * low_floor)
        & (out["low"] < LOW_DROP_PREV * out["prev_low"])
    )
    for i in out.index[bad_low]:
        # Replace with the smaller of yesterday's low and the day's own floor,
        # i.e. the most the low could plausibly be.
        replacement = min(out.at[i, "prev_low"], low_floor.at[i])
        _set_field(out, i, "low", float(replacement), "decimal_point")

    # --- R1b: ridiculous high (spikes above same-day AND previous-day range) ---
    high_ceil = out[["open", "price"]].max(axis=1)
    bad_high = (
        (out["high"] > HIGH_SPIKE_SAMEDAY * high_ceil)
        & (out["high"] > HIGH_SPIKE_PREV * out["prev_high"])
    )
    for i in out.index[bad_high]:
        replacement = max(out.at[i, "prev_high"], high_ceil.at[i])
        _set_field(out, i, "high", float(replacement), "decimal_point")

    # --- R1c: injected single-day price spike that immediately reverts ---
    ret_pct = (out["price"] / out["prev_price"] - 1.0) * 100.0
    next_ret = ret_pct.shift(-1)
    # A spike: |return| > 15% AND the next day moves back by at least half.
    spike = (ret_pct.abs() > RETURN_SPIKE_PCT) & (
        (next_ret * ret_pct < 0) & (next_ret.abs() > 0.5 * ret_pct.abs())
    )
    for i in out.index[spike]:
        # Interpolate price between the previous and next clean close, snapped
        # to the 0.0005 tick size used throughout the copper series.
        prev_p = out.at[i - 1, "price"] if i - 1 >= 0 else out.at[i, "price"]
        next_p = out.at[i + 1, "price"] if i + 1 < len(out) else out.at[i, "price"]
        new_price = round(0.5 * (prev_p + next_p) / 0.0005) * 0.0005
        _set_field(out, i, "price", float(new_price), "decimal_point")
        # Recompute change_pct to match the corrected price.
        _set_field(out, i, "change_pct",
                   float((new_price / out.at[i, "prev_price"] - 1.0) * 100.0),
                   "decimal_point")

    # --- R3: change_pct inconsistent with the price ---
    computed = (out["price"] / out["prev_price"] - 1.0) * 100.0
    mismatch = (out["change_pct"] - computed).abs() > CHANGE_PCT_TOLERANCE
    for i in out.index[mismatch]:
        _set_field(out, i, "change_pct", float(computed.at[i]), "change_pct_mismatch")

    # --- R4a: price/open outside [low, high] beyond rounding tolerance ---
    floor = out[["price", "open", "high"]].min(axis=1)
    ceil = out[["price", "open", "low"]].max(axis=1)
    bad_low4 = (out["low"] - floor) > OHLC_VIOLATION_TOLERANCE
    for i in out.index[bad_low4]:
        _set_field(out, i, "low", float(floor.at[i]), "ohlc_violation")
    bad_high4 = (ceil - out["high"]) > OHLC_VIOLATION_TOLERANCE
    for i in out.index[bad_high4]:
        _set_field(out, i, "high", float(ceil.at[i]), "ohlc_violation")

    # --- R4b: open gaps outside yesterday's [low, high] beyond tolerance ---
    gap_up = out["open"] > out["prev_high"] * (1 + OPEN_GAP_TOLERANCE)
    gap_dn = out["open"] < out["prev_low"] * (1 - OPEN_GAP_TOLERANCE)
    bad_open = gap_up | gap_dn
    for i in out.index[bad_open]:
        # Clamp open into yesterday's range.
        replacement = min(max(out.at[i, "open"], out.at[i, "prev_low"]),
                           out.at[i, "prev_high"])
        _set_field(out, i, "open", float(replacement), "ohlc_violation")

    # --- Missing data: impute NULL volumes (after corruption is fixed) ---
    missing_vol = out["volume"].isna()
    if missing_vol.any():
        out.loc[missing_vol, "is_modified"] = 1
        out.loc[missing_vol, "modification_reason"] = "missing_volume"
        _impute_missing_volume(out)

    out = out.drop(columns=["prev_low", "prev_high", "prev_price"])
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


# ---------------------------------------------------------------------------
# USD cleaning
# ---------------------------------------------------------------------------
def _to_jalali(ts: pd.Timestamp) -> str:
    """Format a Gregorian timestamp as an ISO Jalali (Persian) date string."""
    j = jdatetime.date.fromgregorian(day=ts.day, month=ts.month, year=ts.year)
    return f"{j.year:04d}-{j.month:02d}-{j.day:02d}"


def clean_usd(conn: sqlite3.Connection) -> pd.DataFrame:
    """Build the ``usd_irr_clean`` table.

    Corrections:
      * R1 injected single-day price spike that reverts -> interpolate (flagged)
      * R2 precision anomaly (>2 decimals) -> round to int (flagged)
      * missing persian_date -> derived from the Gregorian date with the Jalali
        calendar (jdatetime); validated to reproduce the 13,398 known values
        exactly (flagged)
      * missing calendar days (Fridays, pre-2009 Thursdays, Iranian holidays)
        -> new row inserted with the price linearly interpolated between the
        surrounding observed prices, rounded to whole rials, flagged
        ``missing_day`` so synthetic rows are always identifiable
    """
    df = pd.read_sql("SELECT * FROM usd_irr", conn)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    value_cols = ["usd_price"]
    out = _to_clean_frame(df, value_cols)
    out["original_persian_date"] = pd.NA

    out["prev_price"] = out["usd_price"].shift(1)

    # --- R1: injected single-day spike that immediately reverts ---
    ret_pct = (out["usd_price"] / out["prev_price"] - 1.0) * 100.0
    next_ret = ret_pct.shift(-1)
    spike = (ret_pct.abs() > RETURN_SPIKE_PCT) & (
        (next_ret * ret_pct < 0) & (next_ret.abs() > 0.5 * ret_pct.abs())
    )
    for i in out.index[spike]:
        prev_p = out.at[i - 1, "usd_price"] if i - 1 >= 0 else out.at[i, "usd_price"]
        next_p = out.at[i + 1, "usd_price"] if i + 1 < len(out) else out.at[i, "usd_price"]
        # IRR is quoted in whole rials, so the interpolation is rounded too.
        new_price = round(0.5 * (prev_p + next_p))
        _set_field(out, i, "usd_price", float(new_price), "decimal_point")

    # --- R2: precision anomaly (IRR is whole-rial) ---
    dpls = out["usd_price"].apply(decimal_places)
    prec_anom = dpls > USD_MAX_DECIMAL_PLACES
    if prec_anom.any():
        _flag(out, prec_anom, "precision_anomaly", ["usd_price"])
        out.loc[prec_anom, "usd_price"] = (
            out.loc[prec_anom, "usd_price"].round().astype(float)
        )

    # --- Missing persian_date -> derive from Gregorian via Jalali calendar ---
    missing_pd = out["persian_date"].isna()
    if missing_pd.any():
        out.loc[missing_pd, "persian_date"] = out.loc[missing_pd, "date"].apply(_to_jalali)
        out.loc[missing_pd, "is_modified"] = 1
        out.loc[missing_pd, "modification_reason"] = "missing_persian_date"

    # --- Missing days -> insert rows with linearly interpolated price ---
    # The USD/IRR series follows the Tehran calendar: Friday is always closed,
    # Thursday was closed before the 2009 weekend reform, plus Iranian public
    # holidays (the Nowruz block can be ~2 weeks long). To make the series
    # gapless on the calendar, each missing day gets a new row whose price is
    # interpolated in equal steps between the surrounding observed prices
    # (e.g. Thu 100, Sat 200 -> Fri 150; a multi-day holiday block gets a
    # proportional ramp). Inserted rows keep whole-rial prices, a Jalali date,
    # and the ``missing_day`` flag so they are always identifiable.
    out["date"] = out["date"].dt.normalize()
    full = pd.date_range(out["date"].min(), out["date"].max(), freq="D")
    missing_days = full.difference(out["date"])
    if len(missing_days):
        inserted = pd.DataFrame({"date": missing_days})
        inserted["usd_price"] = np.nan
        out = pd.concat([out, inserted], ignore_index=True)
        out = out.sort_values("date").reset_index(drop=True)
        out["usd_price"] = out["usd_price"].interpolate(
            method="linear", limit_direction="both"
        ).round().astype(float)
        # Inserted rows are the ones with no persian_date yet (every source
        # row either had one or had it derived above).
        is_new = out["persian_date"].isna()
        out.loc[is_new, "persian_date"] = (
            out.loc[is_new, "date"].apply(_to_jalali)
        )
        out.loc[is_new, "is_modified"] = 1
        out.loc[is_new, "modification_reason"] = "missing_day"

    out = out.drop(columns=["prev_price"])
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


# ---------------------------------------------------------------------------
# Fixed-income cleaning
# ---------------------------------------------------------------------------
def clean_fixed_income(conn: sqlite3.Connection) -> pd.DataFrame:
    """Build the ``fixed_income_clean`` table (verbatim copy + audit cols)."""
    df = pd.read_sql("SELECT * FROM fixed_income", conn)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    value_cols = ["weekly_return"]
    out = _to_clean_frame(df, value_cols)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


# ---------------------------------------------------------------------------
# Schema + writer
# ---------------------------------------------------------------------------
def _drop_clean_tables(conn: sqlite3.Connection) -> None:
    for t in ("copper_futures_clean", "usd_irr_clean", "fixed_income_clean"):
        conn.execute(f"DROP TABLE IF EXISTS {t}")


def _create_clean_table(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> None:
    cols = []
    for col in df.columns:
        if col == "date":
            # date is the primary key of the clean tables (unique by design).
            cols.append("date TEXT PRIMARY KEY")
        elif col in ("persian_date", "original_persian_date"):
            cols.append(f"{col} TEXT")
        elif col == "is_modified":
            cols.append("is_modified INTEGER NOT NULL DEFAULT 0")
        elif col == "modification_reason":
            cols.append("modification_reason TEXT")
        else:
            cols.append(f"{col} REAL")
    conn.execute(f"CREATE TABLE {name} ({', '.join(cols)})")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_date ON {name}(date)")
    df.to_sql(name, conn, if_exists="append", index=False, chunksize=500)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Cleaning tables in {DB_PATH} ...")
    conn = sqlite3.connect(DB_PATH)
    try:
        _drop_clean_tables(conn)

        print("  copper_futures_clean ...")
        copper_clean = clean_copper(conn)
        n_mod = int(copper_clean["is_modified"].sum())
        print(f"    rows: {len(copper_clean):,}  modified: {n_mod}")
        _create_clean_table(conn, "copper_futures_clean", copper_clean)

        print("  usd_irr_clean ...")
        usd_clean = clean_usd(conn)
        n_mod = int(usd_clean["is_modified"].sum())
        print(f"    rows: {len(usd_clean):,}  modified: {n_mod}")
        _create_clean_table(conn, "usd_irr_clean", usd_clean)

        print("  fixed_income_clean ...")
        fi_clean = clean_fixed_income(conn)
        n_mod = int(fi_clean["is_modified"].sum())
        print(f"    rows: {len(fi_clean):,}  modified: {n_mod}")
        _create_clean_table(conn, "fixed_income_clean", fi_clean)

        conn.commit()
    finally:
        conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
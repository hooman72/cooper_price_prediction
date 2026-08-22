# Step 2 — Data quality audit

Audit of the three tables in `data/copper_market.db` for three issue classes:
**overlap/duplicates**, **anomalies** (corrupted values), and **missing data**.
The cleaning script `src/clean_data.py` turns these findings into `*_clean`
tables that keep the original rows and add modification flags.

**Order of operations:** corruption is fixed first, then missing data is
imputed — so the imputer never learns from corrupted values.

## 1. Overlap / duplicates

The ingestion step already deduplicated by date, so **no duplicate dates
exist** in any table:

| table | rows | unique dates | dup rows |
|---|---|---|---|
| copper_futures | 6,532 | 6,532 | 0 |
| usd_irr | 13,719 | 13,719 | 0 |
| fixed_income | 9,171 | 9,171 | 0 |

## 2. Anomalies (corrupted values)

The professor's corruptions are deliberate and obvious, so detection uses
four interpretable rules rather than opaque statistical thresholds.

### R1 — decimal-point / ridiculous value

A field whose value is far outside the range implied by its neighbours.

**Copper — single-field corruptions** (3 rows):

| date | field | original | corrected | why |
|---|---|---|---|---|
| 2008-05-05 | high | 4.2605 | 3.9475 | high > 1.05×max(open,price) AND > 1.10×prev_high |
| 2025-07-30 | low | 4.5030 | 5.5570 | low < 0.95×min(open,price) AND < 0.90×prev_low |
| 2026-01-29 | high | 6.5830 | 6.2035 | high > 1.05×max(open,price) AND > 1.10×prev_high |

**Copper — single-day price spike that reverts** (0 rows after the above fixes):
A close-to-close return > 15% that the next day moves back by at least half.
The 2025-07-31 −22% drop was *not* flagged because it does not revert — the
price stayed at the new ~4.4 level, so it is a genuine crash, not a spike.

**USD — single-day price spike that reverts** (3 rows):

| date | original | corrected | return | next-day return |
|---|---|---|---|---|
| 2018-04-11 | 42,000 | 49,642 | −16.5% | +16.6% (reverts) |
| 2018-09-16 | 112,142 | 129,920 | −17.3% | +10.8% (reverts) |
| 2018-09-24 | 92,697 | 142,082 | −35.3% | +52.0% (reverts) |

Each is replaced by the average of its neighbours, rounded to a whole rial.

### R2 — impossible precision

IRR is quoted in whole rials, so any fractional precision in `usd_irr.usd_price`
is synthetic. **195 rows** across 18 contiguous blocks (2001–2020) have 3–6
decimal places. Each block converges geometrically to a round target
(e.g. `9023.5 → 9023.75 → 9023.876 → … → 9023.999997 → 9024.0`). The
professor replaced real daily moves with this synthetic convergence.

**Correction:** round to the nearest integer. Flagged `precision_anomaly`.

Copper OHLC fields are all on a 0.0005 tick and have at most 4 decimals — no
precision anomalies there.

### R3 — change_pct inconsistent with the price

`change_pct` should equal `(price / prev_price - 1) * 100`. In this dataset
the two always agree (max difference < 0.015), so **0 rows** are flagged.
The rule is kept for completeness and future-proofing.

### R4 — broken OHLC structure

* **R4a:** `price` and `open` must lie within `[low, high]`. 466 rows violate
  this, but 431 are ≤ 0.005 (source rounding artefacts) and left alone. The
  remaining **35 rows** with violations > 0.01 have `high` or `low` clamped
  back into the valid range. Flagged `ohlc_violation`.
* **R4b:** `open` must lie within yesterday's `[low, high]` up to a 5% gap
  tolerance. **2 rows** (2008-12-12 and 2008-12-22, during the financial
  crisis) gap beyond this and have `open` clamped into yesterday's range.
  Flagged `ohlc_violation`.

Total OHLC violations fixed: **42 rows** (35 from R4a + 7 open-outside-[low,high]
cases that also trip R4a + 2 from R4b, with some overlap).

## 3. Missing data

### Missing fields

| table | field | NULLs | handling | reason code |
|---|---|---|---|---|
| copper_futures | volume | 93 | IterativeImputer (model-based, uses price-range correlation) | `missing_volume` |
| usd_irr | persian_date | 321 | derived from Gregorian date via Jalali calendar (`jdatetime`); validated to reproduce the 13,398 known values exactly | `missing_persian_date` |
| fixed_income | — | 0 | none | — |

The 93 missing copper volumes cluster on US holidays / low-activity days
(Sept 11 2001, Jan 1, Jul 4, Thanksgiving, MLK day, Labor day …). They are
imputed with `IterativeImputer`, which models volume as a function of the
day's price range and open-close body, so the imputed value reflects the
day's actual volatility rather than a flat average.

### Missing days (gaps in the series)

Systematic check with `src/date_gap_analysis.py` (re-runnable; re-verify after
appending new data).

- **copper_futures** -- 178 missing business days over 2001-2026, all real
  COMEX closures: 146 US federal holidays, 29 Good Fridays, plus the 9/11
  shutdown (2001-09-12/13) and Christmas Eve 2001-12-24. Additionally 36
  Sunday rows are genuine thin-volume Globex electronic sessions logged on
  Sunday dates -- real data, not corruption. **No spurious gaps.** We do not
  insert rows for non-trading days (a closed exchange has no price to
  estimate).
- **usd_irr** -- 849 missing days excluding Fridays (Iran's weekly closed
  day). Breakdown: 467 Thursdays (the pre-2009 Iranian weekend / half-day),
  367 Iranian public holidays recognised by the `holidays` library, and 15
  residual days that are also Iranian holidays the library misses. **100% of
  gaps are explained by the Iranian calendar.** Unlike copper, a gapless
  calendar series is useful here, so `usd_irr_clean` **fills every missing
  day**: each inserted row's price is linearly interpolated in equal steps
  between the surrounding observed prices (single closed day -> midpoint,
  e.g. Thu 591,000 / Sat 588,500 -> Fri 589,750; multi-day blocks like the
  Nowruz week get a proportional ramp), rounded to whole rials, given a
  Jalali `persian_date`, and flagged `missing_day` (**3,126 inserted rows**).
- **fixed_income** -- perfectly continuous daily series (7 days/week,
  2001-03-27 .. 2026-05-05, 9,171 days). Zero gaps.

> Copper and fixed income keep their natural trading calendars; only USD/IRR
> is made gapless. Synthetic USD rows are always identifiable via the
> `missing_day` flag, so modelling can include or exclude them explicitly.

## Summary of modifications

| table | rows | modified | reasons |
|---|---|---|---|
| copper_futures_clean | 6,532 | 138 | 93 missing_volume, 42 ohlc_violation, 3 decimal_point |
| usd_irr_clean | 16,845 | 3,645 | 3,126 missing_day, 321 missing_persian_date, 195 precision_anomaly, 3 decimal_point |
| fixed_income_clean | 9,171 | 0 | — |

## Clean-table schema

Each clean table mirrors its source plus audit columns:

```
date                TEXT PRIMARY KEY,
<original columns ...>,
is_modified        INTEGER  -- 1 if any field was changed/imputed/row inserted
modification_reason TEXT   -- 'decimal_point', 'precision_anomaly',
                            -- 'change_pct_mismatch', 'ohlc_violation',
                            -- 'missing_volume', 'missing_persian_date',
                            -- 'missing_day', NULL
original_<field>   REAL/TEXT -- pre-correction value for each changed field
```

The clean tables drop the source ``id`` column and key on ``date`` (unique by
design), which keeps inserted gap-fill rows trivial. Original tables are left
untouched. Run `python src/clean_data.py` to (re)build the clean tables.

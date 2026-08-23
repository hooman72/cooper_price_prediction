# Copper Price Prediction -- Final Report

**Business Analytics -- Sharif University of Technology**

Complete code, data lineage and reproducible scripts:
https://github.com/hooman72/cooper_price_prediction

---

## 1. Goal and problem statement

This project predicts the **rial price of copper futures** -- the cost a
rial-denominated buyer faces -- by decomposing it into three prediction
legs:

1. **Copper in USD** (the dollar price of the metal on COMEX).
2. **USD/IRR** (the rial price of one dollar).
3. **Copper in IRR** = (1) × (2), the combined rial-priced copper forecast.

The decomposition is necessary because the rial is a follower of Iranian
monetary conditions and is essentially uncorrelated with the dollar price of
copper at daily frequency; mixing them into one model (as the first
iteration did, using `usd_irr` as a copper feature) is conceptually wrong
and empirically useless. The goal is not an ultra-precise model but a
step-by-step, defensible analysis: inspect and clean the data, engineer
features, build models, evaluate them honestly with interpretable metrics
(MAE, RMSE, directional accuracy), and translate the results into
managerial language -- copper being a key indicator of industrial demand.

## 2. Data summary

| Series | Coverage | Rows | Notes |
|---|---|---:|---|
| Copper futures (OHLCV) | 2001-01 -> 2026-07 | 6,532 | COMEX trading days; final close 6.44 USD/lb |
| USD/IRR | 1980-03 -> 2026-05 | 16,845 | made gapless daily (3,126 interpolated days) |
| Fixed-income rate | 2001-03 -> 2026-05 | 9,171 | calendar daily, weekly value forward-filled |
| US unemployment (UNRATE) | 1948-01 -> 2026-07 | 942 | monthly, FRED |
| Fed funds rate (FEDFUNDS) | 1954-07 -> 2026-07 | 865 | monthly, FRED |
| CPI (CPIAUCSL) | 1947-01 -> 2026-07 | 954 | monthly, FRED; used as YoY inflation |
| Dollar index (DTWEXBGS) | 2006-01 -> 2026-08 | 5,169 | daily, FRED |
| Industrial production (INDPRO) | 1919-01 -> 2026-07 | 1,291 | monthly, FRED; used as YoY |

All series live in one SQLite database (`copper_market.db`). Raw copper
files contained deliberate corruptions (decimal-point errors, impossible
precision, change-percentage mismatches, broken OHLC) detected by four
interpretable rules and repaired in `*_clean` tables with full audit
columns. The five FRED series were fetched from the St. Louis Fed API and
added as `fred_*` tables.

## 3. EDA key points

- **Long upward trend with regime shifts**: ~0.7 USD/lb in 2001 to 6.44 at
  the last observation; commodity super-cycle peak 2006-2008, GFC collapse,
  2011-2020 sideways, sharp re-rating after 2021.
- **Fat-tailed returns**: daily skew -0.32, excess kurtosis 8.5; 1.6% of
  days move more than 5%. Annualised volatility ~27% on average.
- **Volatility clusters** at the 2008 GFC, 2020 COVID and 2022 war spikes.
- **Special point**: a -22.05% single-day fall on 2025-07-31 passes all
  structural checks but exceeds any COMEX daily limit -- flagged as a
  probable undetected corruption.
- **Macro-correlation is ~zero at daily frequency** for both USD/IRR and
  the fixed-income rate; the five FRED US-macro series are likewise
  uncorrelated with daily copper returns.

Charts: `outputs/eda_*.png` (nine figures); narrative: `docs/eda_findings.md`.

## 4. Models built and results

### 4.1 Copper in USD

**Features (16, selected by evidence).** The five required families -- daily
return, weekly return, 20-day moving-average distance, weekly volatility,
multi-day changes (1/3/5-day deltas) -- plus two technical signals added by
forward selection (intraday range fraction, Bollinger %B), four US-macro
features from FRED (unemployment, fed funds, industrial production YoY,
dollar-index momentum) and two local fixed-income features. The set was
pruned from a 37-candidate pool by forward-then-backward greedy selection
under 5-fold walk-forward CV (`src/features_extended.py`); the dropped
features include CPI YoY, the dollar-index mean distance, and the 5/10-day
moving-average distances (redundant with returns/deltas). Monthly FRED
series are release-lag shifted one month to avoid look-ahead. The USD/IRR
feature was **removed** (it is unrelated to the dollar copper price and now
has its own model). Target: next-day return.

**Models.** Linear Regression, Random Forest, XGBoost, LightGBM, the
pretrained Kronos foundation model, a Kronos+fixed-income blend, and an
inverse-RMSE-weighted ensemble of all six.

| Model | MAE (USD/lb) | RMSE | MAPE | Dir. accuracy |
|---|---:|---:|---:|---:|
| Random Forest | **0.268** | **0.311** | **4.29%** | **54.0%** |
| LightGBM | 0.338 | 0.397 | 5.44% | 51.7% |
| Ensemble (all 6) | 0.342 | 0.387 | 5.47% | 51.7% |
| Linear Regression | 0.372 | 0.422 | 5.95% | 47.1% |
| XGBoost | 0.372 | 0.442 | 6.00% | 54.0% |
| Kronos + fixed-income | 0.599 | 0.637 | 9.54% | 44.8% |
| Naive (last price) | 0.303 | 0.344 | 4.84% | 1.1% |
| Kronos-base | 1.025 | 1.065 | 16.37% | 44.8% |

**Did the FRED features help?** A controlled A/B/C comparison (old features
from 2001, old features from 2006, new features from 2006) shows the FRED
features break even with the old set once the training window is held
constant, and backward elimination then dropped two of them as redundant.
US macro variables carry no exploitable signal for daily copper returns --
an honest negative result consistent with the efficient-markets finding
that public macro information is absorbed at longer horizons.

### 4.2 USD/IRR

**Features (8, selected by evidence).** Log-space price features (the rial
went 8k -> 1.8M, so log returns are comparable across regimes) plus the fed
funds rate. The set was pruned from a 28-candidate pool by
forward-then-backward greedy selection under walk-forward CV
(`src/features_usd_extended.py`); the selection eliminated all local
fixed-income features, CPI, the dollar index, and most price lags, keeping
the rial's own moving-average distances (5/20-day), multi-day log deltas
(1/3/5-day), a 5-day lagged return, and the fed funds rate. CV MAE improved
21.9%. Target: next-day log return.

| Model | MAE (rial) | RMSE | MAPE | Dir. accuracy |
|---|---:|---:|---:|---:|
| Naive (last rate) | **49,127** | **67,808** | **3.06%** | 8.0% |
| Linear Regression | 52,208 | 68,215 | 3.30% | 55.2% |
| Random Forest | 72,604 | 90,215 | 4.52% | **59.8%** |
| LightGBM | 108,720 | 132,142 | 6.77% | 48.3% |
| XGBoost | 154,549 | 189,041 | 9.64% | 50.6% |

The rial is a **random walk in levels** (naive wins on point MAE, but
linear regression is now statistically tied after feature selection) because
it moves in discrete policy-driven jumps that models overshoot. But
**direction is 55-60% forecastable** -- and the pruned feature set
sharpened it (Random Forest 59.8%, up from 50.6% before selection).

### 4.3 Copper in IRR (combined)

The rial price of copper is the elementwise product of the two legs. Both
legs are genuine out-of-sample forecasts (trained on data strictly before
each origin, rolled forward 30 days).

| Model pair (copper + USD) | MAE (rial/lb) | RMSE | MAPE | Dir. acc. |
|---|---:|---:|---:|---:|
| Naive × Naive | **622,253** | **749,915** | **6.73%** | 0.0% |
| Lin. Reg. + Lin. Reg. | 1,062,393 | 1,240,738 | 11.57% | 47.1% |
| Lin. Reg. + Random Forest | 1,106,228 | 1,272,985 | 12.07% | 48.3% |
| XGBoost + Random Forest | 1,245,417 | 1,464,241 | 13.22% | 50.6% |
| XGBoost + Lin. Reg. | 1,261,916 | 1,493,076 | 13.37% | 44.8% |
| Random Forest + Random Forest | 1,280,922 | 1,512,465 | 13.75% | 43.7% |

Naive still wins on point error (both legs overshoot the Feb 2026
devaluation and errors compound), but the optimized features cut the
best-pair MAE by 14% from the pre-selection value. Directional accuracy
ranges 44-51% across the top pairs -- more conservative than the
pre-selection 57.5% because the lower-variance models make less extreme
direction calls.

### Live combined forecast (from 2026-05-04, Lin.Reg. + Lin.Reg.)

| Horizon | Copper (USD/lb) | USD/IRR (rial) | Copper (rial/lb) | Change |
|---|---:|---:|---:|---:|
| 1 day | 5.853 | 1,799,512 | 10,533,375 | +0.0% |
| 7 days | 5.838 | 1,823,635 | 10,646,268 | +1.1% |
| 14 days | 5.828 | 1,844,887 | 10,751,115 | +2.1% |
| 30 days | 5.780 | 1,872,518 | 10,822,984 | +2.8% |

The +2.8% 30-day call splits roughly evenly between rial depreciation
(+4.3%) and copper depreciation (-1.1%) -- the three-leg decomposition
separates the hedging decision from the procurement-timing decision.

Full comparison with charts: `results.md` and `outputs/fig_*.png`,
`outputs/ensemble_*.png`, `outputs/usd_*.png`, `outputs/copper_irr_*.png`.

## 5. Managerial interpretation (summary)

- **Decision support**: yes, differently per leg. Copper-USD (4.3% error
  band) supports procurement timing and hedge sizing. USD/IRR direction
  (up to 60% accuracy after feature selection) supports conversion timing.
  The combined decomposition separates the hedging decision from the
  buying-urgency decision.
- **Forecastability**: copper-USD is weakly forecastable (51-54% direction);
  USD/IRR is a random walk in levels but 55-60% directionally forecastable
  with the selected momentum features; US macro data adds nothing at daily
  frequency (controlled comparison + backward elimination).
- **Reading a prediction**: read the decomposition, not just the headline.
  The +2.8% copper-in-rial call is +4.3% currency and -1.1% metal -- act on
  the split, not the sum.
- **Limitations**: three evaluation windows per leg; one probable undetected
  copper corruption (2025-07-31); USD/IRR ends 2026-05-04 (three months
  before copper); no transaction-cost analysis.

The full discussion is in `docs/managerial_interpretation.md` (and its PDF).

## 6. Next steps and limitations

1. **Repair or winsorise the 2025-07-31 anomaly** and re-estimate.
2. **Weekly/monthly decision model**: the controlled comparison proved
   macro features carry no daily signal; they plausibly carry more at
   weekly/monthly horizons.
3. **Extend USD/IRR data**: the rial series ends 2026-05-04; obtaining
   more recent observations would let the combined pipeline use the
   canonical March/April/May backtest origins and produce a live forecast
   from 2026-07-31.
4. **Cost-aware evaluation**: convert directional accuracy into a simulated
   P&L net of spreads, fees and the official/free-market rial spread.
5. **Expand the backtest** to 12+ rolling windows across regimes for
   statistically defensible model ranking.

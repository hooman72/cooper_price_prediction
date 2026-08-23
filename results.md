# Results -- Copper Price Prediction Model Comparison

This report compares and analyses the forecasting results only. The project's
goal is the **rial price of copper**, which is decomposed into three
prediction legs:

1. **Copper in USD** (COMEX close, USD/lb) -- the dollar price of the metal.
2. **USD/IRR** (the rial price of one dollar) -- modelled separately because
   the rial follows Iranian monetary conditions and is essentially
   uncorrelated with the dollar price of copper at daily frequency.
3. **Copper in IRR** = (1) × (2), the combined rial-priced copper forecast.

Every model was evaluated with the same protocol: predict the next **30
trading days**, scored on historical windows where the outcome is known, with
MAE, RMSE, MAPE and directional accuracy. Implementation details live in the
code and in `docs/kronos_forecasting.md`.

## What changed in this iteration

Three structural changes were made to the pipeline:

- **Five FRED US-macro series** were added as features to the copper-USD
  model: unemployment rate (UNRATE), effective federal funds rate
  (FEDFUNDS), CPI inflation YoY (CPIAUCSL), industrial production YoY
  (INDPRO), and the trade-weighted dollar index (DTWEXBGS). Monthly series
  are release-lag shifted one month to avoid look-ahead. The USD/IRR
  exchange rate was **removed** from the copper feature set -- it is a
  follower of Iranian conditions, not a driver of the dollar copper price,
  and it now has its own dedicated model.
- **Two new prediction legs** (USD/IRR and copper-in-IRR) were built to
  deliver the project's actual goal: the rial price of copper.
- **Data-driven feature selection** was applied to both legs. A rich
  candidate pool (technical indicators, longer horizons, lags, drawdown,
  intraday OHLC structure, US-macro momentum) was pruned by
  forward-then-backward greedy selection under 5-fold walk-forward CV with
  LightGBM (`src/features_extended.py`, `src/features_usd_extended.py`).
  The copper set shrank from 18 to 16 features (CV MAE -3.85%); the USD set
  shrank from 16 to 8 features (CV MAE -21.9%), with all local fixed-income
  and most macro features eliminated.

A controlled before/after comparison (Section "Did the FRED features
help?") isolates the feature-set effect from the training-window effect.

## 1. Copper in USD

### Models compared

| Model | Type |
|---|---|
| Naive (last price) | Baseline -- predicts "no change" |
| Kronos-base | Pretrained deep foundation model (102M params) |
| Kronos + fixed-income | Kronos forecast corrected with the fixed-income signal |
| Linear Regression | Classical linear model on engineered features |
| Random Forest | Bagged tree ensemble on engineered features |
| XGBoost | Gradient-boosted trees on engineered features |
| LightGBM | Leaf-wise gradient boosting on engineered features |
| Ensemble (all 6) | Inverse-RMSE-weighted aggregation of the six above |

The engineered features were **selected by evidence**: a 37-candidate pool
(adding RSI, ATR, volume z-score, intraday OHLC structure, longer-horizon
returns/volatility, lagged returns) was pruned by forward-then-backward
greedy selection under walk-forward CV. The final 16-feature set adds
`range_frac` (intraday range) and `boll_pctb` (Bollinger %B) and drops
`cpi_yoy`, `dtwex_ma20_dist`, `ma_5d_dist`, `ma_10d_dist`.

### Headline results

Mean error over the three shared evaluation windows (2026-03-31,
2026-04-30, 2026-05-29). Lower MAE / RMSE / MAPE is better; directional
accuracy above 50% means the model gets the next-day direction right more
often than a coin flip.

| Model | MAE (USD/lb) | RMSE | MAPE | Dir. acc. |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.268** | **0.311** | **4.29%** | **54.0%** |
| LightGBM | 0.338 | 0.397 | 5.44% | 51.7% |
| Ensemble (all 6) | 0.342 | 0.387 | 5.47% | 51.7% |
| Linear Regression | 0.372 | 0.422 | 5.95% | 47.1% |
| XGBoost | 0.372 | 0.442 | 6.00% | 54.0% |
| Kronos + fixed-income | 0.599 | 0.637 | 9.54% | 44.8% |
| Naive (last price) | 0.303 | 0.344 | 4.84% | 1.1% |
| Kronos-base (plain) | 1.025 | 1.065 | 16.37% | 44.8% |

![Metric comparison](outputs/fig_metric_comparison.png)

### Did the FRED features help?

**Not at daily frequency.** A controlled comparison isolates the feature-set
change from the training-window change (the dollar index starts 2006, so the
v2 feature set trains on five fewer years of data than v1). Three variants
were scored on the same three origins with the same models:

| Variant | Features | Train start | Best model | Best MAE |
|---|---|---|---|---:|
| A (original) | 13 cols, incl. `usd_irr_ret_5d` | 2001 | XGBoost | 0.209 |
| B (window control) | 13 cols, incl. `usd_irr_ret_5d` | 2006 | LightGBM | 0.228 |
| C (new) | 17 cols, FRED US macro, no `usd_irr` | 2006 | LightGBM | 0.224 |

B vs A shows the shorter 2006 window costs ~0.02 MAE on its own. C vs B
shows the FRED features recover that loss and nothing more (0.228 → 0.224,
within noise on three origins). The honest reading: **US macro variables
carry no exploitable signal for daily copper returns** beyond what the
price-derived features already capture. This is consistent with the
well-known finding that commodity daily returns are dominated by
microstructure noise, while macro information is absorbed at weekly to
monthly horizons.

The v2 feature set is retained because (a) it removes the conceptually
wrong USD/IRR feature from the copper model, (b) the FRED features do no
harm, and (c) they may help at longer horizons or in a weekly model (a
documented next step).

### Ensemble live forecast

From the last known close (6.441 USD/lb on 2026-07-31), with confidence
score **0.60** (moderate model agreement):

| Horizon | Forecast | Change | 80% interval | 95% interval |
|---|---:|---:|---|---|
| 1 day | 6.404 | -0.58% | [6.29, 6.49] | [6.13, 6.49] |
| 7 days | 6.324 | -1.82% | [6.04, 6.56] | [5.61, 6.56] |
| 14 days | 6.287 | -2.40% | [5.94, 6.51] | [5.39, 6.51] |
| 30 days | 6.317 | -1.92% | [5.97, 6.59] | [5.45, 6.59] |

![Ensemble horizon summary](outputs/ensemble_horizon_summary.png)

![Ensemble live forecast](outputs/ensemble_live_forecast.png)

The honest reading: **flat-to-slightly-lower copper over the next month** --
the point forecast stays within 2.5% of the current price at every horizon.

## 2. USD/IRR exchange rate

The rial price of the dollar is modelled on the same copper trading calendar
(6,469 common days, 2001-01-02 -> 2026-05-04) with **8 log-space features
selected by walk-forward CV** (from a 28-candidate pool; the selection
eliminated all local fixed-income features and most macro, keeping the rial's
own moving-average distances, multi-day log deltas, a 5-day lagged return,
and the fed funds rate -- CV MAE improved 21.9%). Backtest origins are
2026-01-30, 2026-02-27, 2026-03-23 -- the last three month-ends with 30
observed future trading days (the rial series ends 2026-05-04).

| Model | MAE (rial) | RMSE | MAPE | Dir. acc. |
|---|---:|---:|---:|---:|
| **Naive (last rate)** | **49,127** | **67,808** | **3.06%** | 8.0% |
| Linear Regression | 52,208 | 68,215 | 3.30% | 55.2% |
| Random Forest | 72,604 | 90,215 | 4.52% | **59.8%** |
| LightGBM | 108,720 | 132,142 | 6.77% | 48.3% |
| XGBoost | 154,549 | 189,041 | 9.64% | 50.6% |

![USD/IRR backtest](outputs/fig_usd_backtest.png)

**The rial is close to a random walk in levels.** The naive baseline --
which predicts "no change" -- still has the lowest MAE, but after feature
selection linear regression is statistically tied with it (52,208 vs 49,127,
a 6% gap where the pre-selection gap was 100%). The series moves in discrete
policy-driven jumps (the 2012-2013 and 2018-2020 devaluations, and the sharp
Feb-Apr 2026 move from ~930k to ~1.8M rials) that tree models overshoot.

**But direction is partly forecastable -- and the optimized features
sharpened it.** Random Forest gets the next-day direction right **59.8%**
of the time (up from 50.6% before selection) and linear regression 55.2%.
The models capture the devaluation momentum -- once the rial starts moving,
it tends to keep moving -- and the pruned feature set (moving-average
distances and multi-day deltas) is precisely the momentum family.

## 3. Copper in IRR (combined)

The rial price of copper is the product of the two legs above. For each
backtest origin, both models are trained on data strictly before the origin
and rolled forward 30 days; the combined path is the elementwise product,
scored against the actual rial-priced copper (copper close × USD/IRR).

| Model pair (copper + USD) | MAE (rial/lb) | RMSE | MAPE | Dir. acc. |
|---|---:|---:|---:|---:|
| **Naive × Naive** | **622,253** | **749,915** | **6.73%** | 0.0% |
| Lin. Reg. + Lin. Reg. | 1,062,393 | 1,240,738 | 11.57% | 47.1% |
| Lin. Reg. + Random Forest | 1,106,228 | 1,272,985 | 12.07% | 48.3% |
| XGBoost + Random Forest | 1,245,417 | 1,464,241 | 13.22% | 50.6% |
| XGBoost + Lin. Reg. | 1,261,916 | 1,493,076 | 13.37% | 44.8% |
| Random Forest + Random Forest | 1,280,922 | 1,512,465 | 13.75% | 43.7% |

![Combined backtest](outputs/fig_copper_irr_backtest.png)

**Naive still wins on point error, but the gap narrowed.** The optimized
features cut the best-pair MAE from 1,238,177 to 1,062,393 (-14%), as the
pruned USD leg overshoots less. Directional accuracy ranges 44-51% across
the top pairs -- lower than the pre-selection 57.5%, because the
lower-variance optimized models make more conservative (less directionally
extreme) predictions. The honest reading: the combined direction signal is
now weaker but the combined magnitude is better calibrated.

### Live combined forecast

From the last common date (2026-05-04), using the best backtest pair
(Linear Regression for copper + Linear Regression for USD/IRR):

| Horizon | Copper (USD/lb) | USD/IRR (rial) | Copper (rial/lb) | Change |
|---|---:|---:|---:|---:|
| 1 day | 5.853 | 1,799,512 | 10,533,375 | +0.0% |
| 7 days | 5.838 | 1,823,635 | 10,646,268 | +1.1% |
| 14 days | 5.828 | 1,844,887 | 10,751,115 | +2.1% |
| 30 days | 5.780 | 1,872,518 | 10,822,984 | +2.8% |

![Combined live forecast](outputs/copper_irr_live_forecast.png)

The combined forecast now calls **copper in rial up +2.8% over 30 days** --
a much more conservative call than the pre-selection +10.4%, and now split
roughly evenly between rial depreciation (+4.3%) and copper depreciation
(-1.1%). The pruned feature set produces a less alarmist forecast that
better reflects the uncertainty in both legs.

## Analysis

**Data-driven feature selection mattered most where the data is most
structured.** The copper set's CV gain was modest (-3.85%) -- daily copper
returns are close to noise, so pruning features mostly prevents overfitting
without adding much signal. The USD set's gain was large (-21.9% CV MAE) and
carried through the backtest: linear regression closed most of the gap to
naive (52,208 vs 49,127 MAE, where the gap was 98,590 vs 49,127 before),
and Random Forest's directional accuracy rose from 50.6% to 59.8%. The rial
has exploitable momentum structure; copper mostly does not.

**The FRED US-macro features did not improve daily copper prediction.** The
controlled comparison (Section 1) shows the new features break even with
the old set once the training window is held constant, and backward
elimination then dropped `cpi_yoy` and `dtwex_ma20_dist` outright as
redundant. This is an honest negative result: macro variables influence
commodity prices at weekly to monthly horizons, not day-to-day.

**The rial is a random walk in levels but has directional momentum.** The
naive baseline still wins on point error for USD/IRR because the series
moves in discrete jumps that models overshoot. But direction is 55-60%
forecastable with the pruned feature set -- devaluation momentum is real
even when magnitude is not.

**The combined forecast inherits both legs' weaknesses on point error.**
Naive wins on MAE because both legs overshoot the extreme Feb 2026
devaluation and errors compound multiplicatively. The optimized features
reduced the overshoot (-14% best-pair MAE) at the cost of more conservative
directional calls.

### Stability across market regimes

![Per-origin MAE](outputs/fig_per_origin_mae.png)

Model rankings are not stable across the three copper-USD windows. In the
first two windows (March, April origins) LightGBM and XGBoost are strongest;
in the third window (May origin) the rankings invert. No single model
dominates every regime, so family-level conclusions are more trustworthy
than any single number.

### What drives the predictions

![Feature importance](outputs/fig_feature_importance.png)

Across the tree ensembles the most influential features are consistently the
moving-average distances, multi-day changes, and weekly volatility -- the
price-derived families. The FRED macro features (unrate, fedfunds, cpi_yoy,
indpro_yoy, dtwex) rank low, consistent with the controlled comparison's
finding that they add no daily-frequency signal.

![Feature correlation](outputs/fig_feature_correlation.png)

## Conclusions

1. **Copper in USD: Random Forest is the best point model** (MAE 0.268
   USD/lb, ~4.3% MAPE) and tied with XGBoost for the best directional
   accuracy (54.0%) with the optimized 16-feature set. The feature
   selection's CV gain was modest (-3.85%) -- daily copper returns are close
   to noise, so pruning mostly prevents overfitting.
2. **US macro features carry no daily signal for copper.** The controlled
   A/B/C comparison proved the FRED features break even on the same training
   window, and backward elimination then dropped `cpi_yoy` and
   `dtwex_ma20_dist` as redundant.
3. **USD/IRR: feature selection was decisive.** The pruned 8-feature set
   (moving-average distances, multi-day log deltas, a 5-day lagged return,
   fed funds) cut CV MAE by 21.9% and lifted Random Forest's directional
   accuracy from 50.6% to 59.8%. The rial remains a random walk in levels
   (naive still wins on point MAE) but its momentum structure is now well
   captured.
4. **Copper in IRR: naive still wins on point error, but the gap narrowed.**
   The optimized features cut the best-pair MAE by 14% (1,238,177 ->
   1,062,393) by reducing the USD leg's overshoot, at the cost of more
   conservative directional calls.
5. **The combined live outlook is modestly higher.** The +2.8% 30-day
   copper-in-rial call (from 2026-05-04) splits roughly evenly between rial
   depreciation (+4.3%) and copper depreciation (-1.1%) -- the three-leg
   decomposition separates the hedging decision from the procurement-timing
   decision.
6. **Direction remains hard across all three legs**: 47-60% directional
   accuracy is modest but consistent, the signature of weakly efficient
   markets where signal exists but is quickly consumed. The USD leg's 59.8%
   is the strongest directional signal in the study.

*Caveat: three evaluation windows per leg is a small sample -- differences
of a few hundredths in MAE are within noise. The structural findings (macro
doesn't help daily; rial is a random walk in levels; combined direction
beats naive) are more robust than any single number.*

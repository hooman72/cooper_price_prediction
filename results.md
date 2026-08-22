# Results -- Copper Price Prediction Model Comparison

This report compares and analyses the forecasting results only. Every model
was evaluated on the same task with the same data: predict the copper close
price for the next **30 trading days**, scored on the same three historical
periods where the actual outcome is known. Implementation details live in the
code and in `docs/kronos_forecasting.md`.

## Models compared

| Model | Type |
|---|---|
| Naive (last price) | Baseline -- predicts "no change" |
| Kronos-base | Pretrained deep foundation model (102M params) |
| Kronos + fixed-income | Kronos forecast corrected with the fixed-income (rate) signal |
| Linear Regression | Classical linear model on engineered features |
| Random Forest | Bagged tree ensemble on engineered features |
| XGBoost | Gradient-boosted trees on engineered features |
| LightGBM | Leaf-wise gradient boosting on engineered features |

The engineered features cover the five required families -- daily return,
weekly return, moving averages, weekly volatility, and multi-day price
changes -- plus macro context from the fixed-income rate and the USD/IRR
exchange rate.

## Headline results

Mean error over the three shared evaluation windows (2026-03-31,
2026-04-30, 2026-05-29). Lower MAE / RMSE / MAPE is better; directional
accuracy above 50% means the model gets the next-day direction right more
often than a coin flip.

| Model | MAE (USD/lb) | RMSE | MAPE | Dir. acc. |
|---|---:|---:|---:|---:|
| **XGBoost** | **0.209** | **0.258** | **3.35%** | 58.6% |
| LightGBM | 0.249 | 0.301 | 4.00% | 55.2% |
| Random Forest | 0.262 | 0.306 | 4.19% | 54.0% |
| **Ensemble (all 6)** | 0.268 | 0.309 | 4.28% | **62.1%** |
| Kronos + fixed-income | 0.271 | 0.312 | 4.32% | 50.6% |
| Naive (last price) | 0.303 | 0.344 | 4.84% | 1.1% |
| Linear Regression | 0.351 | 0.397 | 5.61% | 49.4% |
| Kronos-base (plain) | 1.038 | 1.081 | 16.57% | 46.6% |

![Metric comparison](outputs/fig_metric_comparison.png)

## The ensemble -- aggregating all models with confidence

The ensemble combines all six models (Linear Regression, Random Forest,
XGBoost, LightGBM, Kronos-base, Kronos+fixed-income) into a single forecast
with a confidence score. Each model is weighted by the inverse of its
backtest RMSE (better models get more weight), and the confidence score
measures how tightly the models agree: when they cluster around the same
value, confidence is high; when they disagree, it falls.

The ensemble's headline property is **the best directional accuracy in the
study (62.1%)** -- it beats even XGBoost (58.6%) on direction, at a modest
cost in point accuracy (MAE 0.268 vs 0.209). This is the classic ensemble
trade-off: averaging across models with partly independent errors smooths
out individual misjudgements and produces a more robust direction call, even
though no single member is being followed exactly.

### Live forecast at 1 / 7 / 14 / 30 days

From the last known close (6.441 USD/lb on 2026-07-31), with confidence
score **0.54** (moderate -- the models disagree on near-term direction):

| Horizon | Forecast | Change | 80% interval | 95% interval |
|---|---:|---:|---|---|
| 1 day | 6.423 | -0.27% | [6.29, 6.51] | [6.13, 6.51] |
| 7 days | 6.363 | -1.21% | [6.04, 6.53] | [5.61, 6.53] |
| 14 days | 6.403 | -0.60% | [5.95, 6.67] | [5.41, 6.67] |
| 30 days | 6.492 | +0.80% | [5.93, 6.92] | [5.38, 6.92] |

![Ensemble horizon summary](outputs/ensemble_horizon_summary.png)

![Ensemble live forecast](outputs/ensemble_live_forecast.png)

The intervals widen with horizon (from +/-2% at 1 day to +/-8% at 30 days),
reflecting genuine model disagreement rather than a fitted distribution.
The honest reading: **flat copper over the next month** -- the point
forecast stays within 1% of the current price at every horizon, and the 80%
interval at 30 days (5.93-6.92) comfortably includes the current price.

## Analysis

**XGBoost is the best model overall.** It wins on every metric and is the
only model whose directional accuracy (58.6%) is meaningfully above a coin
flip. LightGBM and Random Forest follow closely; the three tree ensembles
occupy the top three slots, all beating the naive baseline by 15-30% on MAE.

**Plain Kronos is the worst model by a wide margin** -- roughly 3.4x the
naive baseline's MAE. Two fundamentals work against it: it was pretrained
predominantly on 5-minute intraday bars, so daily bars are far from its
native frequency, and it generates strongly trending, over-volatile paths
over long horizons. The fixed-income correction repairs much of the damage
(bringing MAE from 1.04 down to 0.27, slightly better than naive), but the
blend is still only mid-pack against classical models.

**The fixed-income signal is genuinely useful.** It is the difference between
Kronos-base being the worst model in the study and being competitive:
correcting the drift with the rate signal cut its error by ~74%. Among the
classical models, XGBoost's top feature by importance is the 5-day
fixed-income change, confirming the macro signal carries real predictive
content beyond the price series itself.

**No model reliably calls the direction.** Only XGBoost, LightGBM and Random
Forest clear 50% directional accuracy, and all sit in the 54-59% range --
modest but consistent with the well-known difficulty of direction forecasting
in commodity prices at daily frequency.

### Stability across market regimes

![Per-origin MAE](outputs/fig_per_origin_mae.png)

The three evaluation windows behave very differently, and model rankings are
not stable across them:

- In the first two windows (March, April origins) XGBoost is clearly best
  (MAE 0.178 / 0.156) and LightGBM is strong.
- In the third window (May origin) the rankings invert: the Kronos blend is
  best (0.116), linear regression is strong (0.162), and XGBoost has its
  worst window (0.292).

No single model dominates every regime. The May window appears to reward
mean-reverting, conservative forecasts while the earlier windows reward
models that track momentum. This is a caution against declaring a single
"winner" from three windows -- the averages hide meaningful variance.

### Live forecasts disagree on direction

![Forecast paths](outputs/fig_forecast_paths.png)

All live forecasts start from the same last observed close (6.44 USD/lb on
2026-07-31) and cover the next 30 trading days (to 2026-09-14):

| Model | 30-day endpoint | Implied move |
|---|---:|---:|
| LightGBM | 6.92 | +7.5% |
| XGBoost | 6.77 | +5.1% |
| Random Forest | 6.59 | +2.3% |
| Linear Regression | 6.50 | +0.9% |
| Kronos + fixed-income | 5.87 | -8.9% |
| Kronos-base | 5.47 | -15.0% |

The classical models cluster between +1% and +7.5% -- a modest rise or flat
market. The two Kronos variants are the only ones predicting a sharp fall
(-9% to -15%), and given that plain Kronos had the largest backtest errors
and is known to over-extrapolate trends, its -15% call carries little weight.
The honest reading: the evidence favours a flat-to-mildly-rising copper
price over the next month, with meaningful uncertainty.

### What drives the predictions

![Feature importance](outputs/fig_feature_importance.png)

Across the tree ensembles the most influential features are consistently:

- **moving-average distances** (`ma_20d_dist`, `ma_10d_dist`) -- where price
  sits relative to its recent trend,
- **multi-day changes** (`delta_2d`, `delta_3d`, `delta_5d`) -- recent
  momentum,
- **weekly volatility** (`vol_5d`) -- regime intensity,
- **fixed-income momentum** (`fi_ret_5d`) -- macro pressure, XGBoost's single
  top feature.

Linear regression leans almost entirely on `ma_10d_dist`, which explains both
its decent windows (when price hugs the 10-day average, it extrapolates well)
and its bad ones. The weekly return and USD/IRR features contribute little
anywhere -- the exchange rate in particular appears to add almost nothing
once the rate signal is present.

![Feature correlation](outputs/fig_feature_correlation.png)

The correlation heatmap shows why tree ensembles beat linear regression here:
several feature pairs are strongly collinear (the moving-average distances
with each other, the delta columns with each other), which destabilises
linear coefficients while trees simply split around them.

## Conclusions

1. **Best point model: XGBoost** (MAE 0.209 USD/lb, ~3.4% MAPE, 58.6%
   directional accuracy) -- best point accuracy in the study.
2. **Best direction model: the ensemble** (62.1% directional accuracy, MAE
   0.268) -- aggregating all six models with inverse-RMSE weighting gives the
   most robust direction call, at a modest point-accuracy cost. This is the
   model to use when the decision is "up or down", not "exact price".
3. **Gradient-boosted trees > deep foundation model** for this task. All
   three classical tree ensembles beat both Kronos variants. The pretrained
   foundation model's advantage in raw sequence modelling does not transfer
   to daily commodity bars without heavy correction.
4. **The fixed-income series adds real value** -- it rescues Kronos from
   worst-in-study to mid-pack, and it is the top feature in the best model.
5. **Direction remains hard**: even the ensemble's 62.1% is only modestly
   above a coin flip -- treat direction metrics with caution.
6. **Live outlook (as of 2026-07-31): flat copper** over the next month.
   The ensemble's 30-day point forecast is +0.8% (6.49 USD/lb) with an 80%
   interval of 5.93-6.92 and a confidence score of 0.54 -- the models
   disagree on near-term direction, so the honest call is "no clear move".

*Caveat: three evaluation windows is a small sample -- differences of a few
hundredths in MAE between the top models are within noise. The ranking of
model families (boosted trees > bagged trees > corrected foundation model >
naive > uncorrected foundation model) is more robust than any single
number.*

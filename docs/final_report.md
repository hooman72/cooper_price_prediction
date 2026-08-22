# Copper Price Prediction -- Final Report

**Business Analytics -- Sharif University of Technology**

Complete code, data lineage and reproducible scripts:
https://github.com/hooman72/cooper_price_prediction

---

## 1. Goal and problem statement

This project predicts the future price of copper futures from its own
history plus two macro series: the USD/IRR exchange rate and a fixed-income
(risk-free rate) series. The goal is not an ultra-precise model but a
step-by-step, defensible analysis: inspect and clean the data, engineer
features, build models, evaluate them honestly with interpretable metrics
(MAE, RMSE), and translate the results into managerial language for
financial and economic decision-making -- copper being a key indicator of
industrial demand.

## 2. Data summary

| Series | Coverage | Rows | Notes |
|---|---|---:|---|
| Copper futures (OHLCV) | 2001-01 -> 2026-07 | 6,532 | COMEX trading days; final close 6.44 USD/lb |
| USD/IRR | 1980-03 -> 2026-05 | 16,845 | made gapless daily (3,126 interpolated days) |
| Fixed-income rate | 2001-03 -> 2026-05 | 9,171 | calendar daily, weekly value forward-filled |

All series live in one SQLite database (`copper_market.db`). Raw files
contained deliberate corruptions (decimal-point errors, impossible
precision, change-percentage mismatches, broken OHLC structure) which were
detected by four interpretable rules and repaired in `*_clean` tables with
full audit columns. Missing copper volumes were imputed; the USD/IRR series
was completed with linear interpolation on non-trading (Iranian calendar)
days.

## 3. EDA key points

- **Long upward trend with regime shifts**: ~0.7 USD/lb in 2001 to 6.44 at
  the last observation; commodity super-cycle peak 2006-2008, GFC collapse,
  2011-2020 sideways, sharp re-rating after 2021.
- **Fat-tailed returns**: daily skew -0.32, excess kurtosis 8.5; 1.6% of
  days move more than 5%. Annualised volatility ~27% on average.
- **Volatility clusters** at the 2008 GFC, 2020 COVID and 2022 war spikes
  (>60% annualised), motivating the weekly-volatility feature.
- **Special point**: a -22.05% single-day fall on 2025-07-31 exists in the
  raw data and passes all structural checks, but exceeds any COMEX daily
  limit -- flagged as a probable undetected corruption and documented (the
  neighbouring 2025-07-30 row *was* a caught decimal-point corruption).
- **Macro-correlation is ~zero at daily frequency** for both USD/IRR and
  the fixed-income rate; only multi-day macro momentum carries signal.

Charts: `outputs/eda_*.png` (nine figures); narrative: `docs/eda_findings.md`.

## 4. Models built and results

**Features (13).** The five required families -- daily return, weekly
return, moving averages (5/10/20-day distances), weekly volatility,
multi-day changes (1/2/3/5-day deltas) -- plus macro momentum features from
the fixed-income rate and USD/IRR. Target: next-day return (models roll
forward recursively to produce 30-day paths).

**Models.** Linear Regression, Random Forest, XGBoost, LightGBM (all trained
on the engineered features), the pretrained Kronos foundation model
(102M-parameter daily OHLCV forecaster), and a Kronos+fixed-income blend.
Every model was evaluated on the same three historical 30-day windows with
identical metrics.

| Model | MAE (USD/lb) | RMSE | MAPE | Dir. accuracy |
|---|---:|---:|---:|---:|
| XGBoost | **0.209** | **0.258** | **3.35%** | **58.6%** |
| LightGBM | 0.249 | 0.301 | 4.00% | 55.2% |
| Random Forest | 0.262 | 0.306 | 4.19% | 54.0% |
| Kronos + fixed-income | 0.271 | 0.312 | 4.32% | 50.6% |
| Naive (last price) | 0.303 | 0.344 | 4.84% | 1.1% |
| Linear Regression | 0.351 | 0.397 | 5.61% | 49.4% |
| Kronos-base | 1.038 | 1.081 | 16.57% | 46.6% |

**How well did the models do?** All three tree ensembles beat the naive
baseline by 15-30% on MAE -- a real, if modest, edge. XGBoost is best on
every metric and is the only model with a meaningful direction edge (58.6%
vs a coin flip). Linear regression is hurt by feature collinearity; plain
Kronos -- a 5-minute-bar pretrained foundation model -- over-extrapolates
trends on daily data and finishes last, though its fixed-income-corrected
blend recovers to mid-pack. Model rankings are not stable across the three
windows, so family-level conclusions (boosted trees best) are more
trustworthy than any single number.

**Live outlook (from 2026-07-31):** the classical models project copper at
+1% to +7.5% over 30 trading days; the (backtest-weak) Kronos variants call
-9% to -15% and are discounted.

Full comparison with charts: `results.md` and `outputs/fig_*.png`.

## 5. Managerial interpretation (summary)

- **Decision support**: yes, as an input -- a ~3.4% average monthly error
  band supports procurement timing and hedge sizing; it cannot support
  leveraged speculation.
- **Forecastability**: partial -- consistent 55-60% directional accuracy is
  the signature of a weakly efficient market; expect the edge to be unstable
  and consumed by costs.
- **Reading a prediction**: the sign of the predicted change advises
  advancing vs delaying purchases; at the data cut-off the honest reading is
  "flat to mildly rising", with any call beyond +/-5% to be checked against
  fundamentals before acting.
- **Limitations**: three evaluation windows only; one probable undetected
  data corruption (2025-07-31); macro series contribute mainly at longer
  horizons; no transaction-cost analysis.

The full discussion is in `docs/managerial_interpretation.md` (and its PDF).

## 6. Next steps and limitations

1. **Repair or winsorise the 2025-07-31 anomaly** and re-estimate; also
   audit the other suspicious 2025 moves (+13.1% on 07-08, -8.8% on 04-04).
2. **Expand the backtest** to 12+ rolling windows across regimes for
   statistically defensible model ranking.
3. **Weekly decision model**: the macro series plausibly carry more signal
   at weekly/monthly horizons; the current pipeline generalises directly.
4. **Cost-aware evaluation**: convert directional accuracy into a simulated
   P&L net of spreads and fees.
5. **Ensemble**: average XGBoost/LightGBM/RF paths -- their errors are
   partly independent, so the ensemble should dominate any single model.

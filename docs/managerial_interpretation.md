# Managerial Interpretation -- Copper Price Prediction

This section answers the four management questions required by the project
brief. It deliberately avoids implementation detail; the full technical
comparison is in `results.md`, and the complete project code is public at
https://github.com/hooman72/cooper_price_prediction.

## 1. Can this model help decision-making?

**Yes -- as one input among several, not as an oracle.** The best model
(XGBoost) predicts the average next-month copper price to within roughly
0.21 USD/lb (about 3.4% of the current price of ~6.44 USD/lb), and gets the
day-to-day direction right about 59% of the time. For planning decisions --
budgeting input costs, timing procurement, setting hedge ratios -- a 3-4%
average error band is genuinely useful: it is tight enough to distinguish a
"flat month" from a "5% move" scenario. It is far too loose to support
day-trading or leveraged positions, where a 3% error in either direction can
erase any edge.

The practical value is in **scenario framing**. A procurement manager can use
the model band (+/-4% over a month) to decide whether to lock in prices now
or wait; the model's honest answer most of the time will be "the next month
looks like the recent past", which itself is decision-relevant when the
alternative is guessing.

## 2. Is the market forecastable at all?

**Partially, and modestly.** The evidence from our own backtests:

- A naive "tomorrow equals today" rule is hard to beat on point error -- it
  already achieves ~4.8% MAPE over a 30-day horizon.
- The best models beat it by 15-30% on error and, more importantly, by
  8-9 percentage points on directional accuracy (58.6% vs ~50% coin flip).
  Consistent 55-60% directional accuracy is the signature of a weakly
  efficient market: there is real signal, but it is quickly consumed.
- Deep-learning "foundation" models (Kronos) *underperformed* the naive rule
  on this daily data -- additional model complexity bought nothing.

So: copper is **not** efficiently forecastable at daily horizon in the
strong sense, but short-horizon momentum/trend and macro-rate information
carry exploitable, modest signal. Expect the edge to be unstable across
regimes (our per-origin results flip rankings) and to shrink with
transaction costs.

## 3. If copper's predicted price is positive or negative -- what does it mean?

Two readings, both important:

- **Sign of predicted change (direction).** A positive predicted return
  means the model expects copper to be dearer next month; buyers with
  flexible timing should consider advancing purchases or hedging; sellers
  (miners, scrap holders) can reasonably wait. A negative prediction
  reverses the advice. With ~59% directional accuracy, each individual call
  is only slightly better than a coin flip -- the value comes from acting on
  many independent calls, not from trusting one.
- **Level of the forecast itself.** Our models always produce a positive
  price (they predict returns around the last observed price); a *negative
  or zero* price would signal a broken model, not a market view. The
  meaningful managerial quantity is the predicted 30-day change: at the last
  data point (2026-07-31), the classical models cluster between +1% and
  +7.5%, i.e. a flat-to-mildly-rising copper market into September 2026.
  The two deep-model variants, both poor performers on the backtest,
  instead call -9% to -15%; we discount those.

## 4. What are the limitations of our analysis?

1. **Small evaluation sample.** Three 30-day backtest windows is indicative,
   not statistically robust; differences of a few hundredths in MAE between
   top models are within noise.
2. **Unresolved data quality issues.** Late-July 2025 contains a -22%
   single-day "crash" that is internally consistent but beyond any COMEX
   price limit -- almost certainly an undetected corruption. Every model
   trained on the clean tables absorbed it; it inflates measured volatility
   and may distort 2025-era predictions.
3. **Macro series add little at daily horizon.** Contemporaneous correlation
   between copper returns and both the fixed-income rate and USD/IRR is
   ~zero; only 5-day macro momentum carries (weak) signal. A weekly or
   monthly decision model would likely extract more from these series.
4. **Regime instability.** Model rankings invert across evaluation windows;
   a model chosen today may be the wrong one next quarter. Recalibration
   cadence matters more than model choice.
5. **No transaction costs or tradability analysis.** A 58.6% directional
   edge sounds attractive but says nothing about whether it survives spreads,
   fees and slippage in execution.
6. **One commodity, one market, one decade-heavy sample.** Findings should
   not be generalised to other metals or frequencies without re-testing.

## Bottom line for management

Treat the XGBoost forecast band as a cheap, reproducible second opinion on
copper's next month -- useful for procurement timing and hedge sizing,
useless for speculation. Trust direction more than magnitude, re-estimate
quarterly, and investigate any predicted move beyond +/-5% against
fundamental news before acting on it.

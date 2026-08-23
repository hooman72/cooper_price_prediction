# Managerial Interpretation -- Copper Price Prediction

This section answers the four management questions required by the project
brief. It deliberately avoids implementation detail; the full technical
comparison is in `results.md`, and the complete project code is public at
https://github.com/hooman72/cooper_price_prediction.

The project's goal is the **rial price of copper**. The analysis is built in
three legs -- copper in USD, the USD/IRR exchange rate, and their combined
product -- because the rial is driven by Iranian monetary conditions and is
essentially uncorrelated with the dollar price of the metal. The two legs
answer different managerial questions and are reported separately.

## 1. Can this model help decision-making?

**Yes -- as one input among several, not as an oracle, and for different
decisions in each leg.**

**Copper in USD (the commodity view).** The best point model (Random
Forest) predicts the average next-month copper price to within roughly 0.27
USD/lb (about 4.3% of the current price of ~6.44 USD/lb). The aggregating
ensemble provides explicit 80%/95% confidence intervals at 1, 7, 14 and 30
days. For planning decisions -- budgeting input costs, timing procurement,
setting hedge ratios -- a 4-5% average error band is genuinely useful: it
distinguishes a "flat month" from a "5% move" scenario. It is far too loose
for day-trading or leveraged positions.

**USD/IRR (the currency view).** Point prediction of the exchange rate is
close to hopeless -- the naive "no change" rule beats every model on MAE,
because the rial moves in discrete policy-driven devaluation jumps. What the
model *does* deliver is **direction**: after data-driven feature selection
(pruned from 16 to 8 features, CV MAE -21.9%), Random Forest calls the
next-day direction right **60%** of the time, up from 51% before selection.
The surviving features are the rial's own moving-average distances and
multi-day log deltas -- i.e. devaluation momentum. For a treasury manager,
that is exactly the signal that matters for timing rial-to-dollar
conversions: when the model says "direction: up", moving sooner rather than
later has measurable value even without a magnitude estimate.

**Copper in IRR (the combined view).** The combined forecast separates the
two effects -- at the data cut-off it calls copper-in-rial up +2.8% over 30
days, of which +4.3% is rial depreciation and -1.1% is the metal. That
decomposition is the practical output: the expected cost change for a
rial-denominated buyer is mostly a **currency-hedging problem, not a
procurement-timing problem**, and the two call for completely different
actions (hedge the rial exposure vs advance/delay physical purchases).

## 2. Is the market forecastable at all?

**Differently in each leg -- and the differences are themselves informative.**

- **Copper in USD: partially, modestly.** The best models beat the naive
  rule by ~10-20% on point error, and directional accuracy sits in the
  51-54% range -- consistent with the signature of a weakly efficient
  market. Notably, this iteration added five US macro variables
  (unemployment, fed funds rate, CPI inflation, industrial production,
  dollar index) and a controlled comparison showed **they add no
  daily-frequency signal**: markets absorb public macro information well
  before the daily bar closes. The exploitable edge lives in short-horizon
  price dynamics (momentum, mean reversion, volatility), not in public
  macro data.
- **USD/IRR: a random walk in levels, but with strong directional
  momentum.** The naive rule wins every point metric -- the rial's large
  discrete jumps defeat magnitude forecasting. Yet direction is 55-60%
  forecastable (the best directional signal in the study after feature
  selection), because devaluations, once started, persist. The managerial
  reading: you cannot predict *how far* the rial will fall, but you can
  detect *that* it is falling with better-than-coin-flip reliability.
- **Deep-learning "foundation" models (Kronos) underperformed the naive
  rule** on this daily data -- additional complexity bought nothing on its
  own.

So: copper is weakly forecastable at daily horizon; the rial is not
forecastable in magnitude but is in direction; and public macro data
contributes essentially nothing at the daily frequency in either leg.

## 3. If copper's predicted price is positive or negative -- what does it mean?

Two readings, both important:

- **Sign of predicted change (direction).** A positive predicted return
  means the model expects copper to be dearer next month; buyers with
  flexible timing should consider advancing purchases or hedging; sellers
  (miners, scrap holders) can reasonably wait. A negative prediction
  reverses the advice. Each individual call is only modestly better than a
  coin flip (51-57% across the legs) -- the value comes from acting on many
  independent calls, not from trusting one.
- **Level of the forecast itself.** Our models always produce a positive
  price (they predict returns around the last observed price); a *negative
  or zero* price would signal a broken model, not a market view. The
  meaningful managerial quantity is the predicted change at a chosen
  horizon.

**In the rial-priced combined view, read the decomposition, not just the
headline.** The +2.8% 30-day copper-in-rial forecast decomposes into +4.3%
currency and -1.1% metal. Acting on the headline alone would trigger
procurement acceleration; acting on the decomposition shows the modest
expected rise is a currency effect. Any combined move beyond +/-5% should be
checked against this decomposition and fundamental news before acting on it.

## 4. What are the limitations of our analysis?

1. **Small evaluation sample.** Three 30-day backtest windows per leg is
   indicative, not statistically robust; differences of a few hundredths in
   MAE are within noise.
2. **Unresolved data quality issues.** Late-July 2025 contains a -22%
   single-day "crash" in copper that is almost certainly an undetected
   corruption. The USD/IRR series ends 2026-05-04 (three months before
   copper), so the combined pipeline's live forecast starts from a
   three-month-stale exchange rate and its backtest windows are shifted
   accordingly.
3. **Macro series add nothing at daily horizon.** The controlled comparison
   proved this for five US FRED series. A weekly or monthly decision model
   would plausibly extract more from macro data.
4. **Regime instability.** Model rankings invert across evaluation windows;
   recalibration cadence matters more than model choice.
5. **Point forecasts of the rial fail by construction.** The naive rule
   beats every model on magnitude during devaluation episodes; only the
   direction signal survives. Combined-leg point errors compound both
   legs' overshoot.
6. **No transaction costs or tradability analysis.** A 55% directional edge
   says nothing about whether it survives spreads, fees and slippage --
   especially acute in rial conversion, where the official/free-market
   spread is itself a policy variable.
7. **One commodity, two markets, no crisis dummy.** Findings should not be
   generalised to other metals, frequencies or sanctions regimes without
   re-testing.

## Bottom line for management

Treat the three forecasts as three separate decision inputs:

- **Copper in USD** (Random Forest point + ensemble intervals): use for
  procurement timing and budgeting input costs; a 4.3% error band is
  decision-grade for planning, not for speculation.
- **USD/IRR direction** (Random Forest, up to 60% accuracy after feature
  selection): use as a conversion-timing signal -- when direction says "up",
  converting rial to dollar sooner has measurable expected value; do not
  expect a magnitude forecast.
- **Copper in IRR** (combined, with decomposition): always read the split
  before acting. At the data cut-off the +2.8% 30-day change is +4.3%
  currency and -1.1% metal -- a hedging problem, not a buying-urgency
  problem.

Trust direction more than magnitude, re-estimate quarterly, and investigate
any predicted move beyond +/-5% against the decomposition and fundamental
news before acting on it.

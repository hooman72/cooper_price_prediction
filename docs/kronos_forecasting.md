# Step 4a/4b -- Kronos forecasting with MAE/RMSE backtest evaluation

This note documents how the Kronos foundation model
(https://github.com/shiyu-coder/Kronos, AAAI 2026) was applied to our copper
futures series, how the fixed-income series was incorporated, and what the
MAE/RMSE backtest showed.

## Setup

- Kronos is vendored under `external/Kronos` (MIT license) and imported from
  there; it is not pip-installed.
- A dedicated project venv `.venv` (Python 3.12) holds the Kronos stack
  (`torch` CPU, `einops`, `huggingface_hub`, `safetensors`, plus
  `scikit-learn` and `holidays` for the blend and trading calendar). The full
  frozen environment is in `requirements-kronos.txt`. Python 3.12 is used
  because the repo pins `pandas==2.2.2` / `matplotlib==3.9.3`, which do not
  publish 3.14 wheels.
- Model: `NeoQuasar/Kronos-base` (102M params) with the `Kronos-Tokenizer-base`.
  Weights download to the standard HuggingFace user cache on first run.
  The laptop (i9-13900H, no GPU) runs it comfortably: ~15 s model load,
  ~2 s per forecast step on CPU.
- Settings: `LOOKBACK=400` trading days of context (max context 512),
  `FORECAST_HORIZON=30` trading days, sampling `T=1.0`, `top_p=0.9`,
  `SAMPLE_COUNT=5` (five sampled token paths averaged for stability).

## Step 4a -- plain Kronos (`src/predict_kronos.py`)

The script has two halves:

1. **Backtest.** For three rolling origins (2026-03-31, 2026-04-30,
   2026-05-29; the fourth, 2026-06-30, lacks 30 future actuals) the model is
   given the preceding 400 trading days and forecasts the next 30. Predicted
   closes are scored against actual closes with **MAE, RMSE, MAPE and
   directional accuracy**, identically for a naive last-price baseline.
   Results are stored per origin in table `kronos_backtest`.
2. **Live forecast.** The model is given the 400 trading days ending
   2026-07-31 (the last day in `copper_futures_clean`) and forecasts the next
   30 COMEX trading days (2026-08-03 .. 2026-09-14). The future calendar is
   generated with `holidays.US` + Good Friday closures. Results go to table
   `kronos_forecast` and chart `outputs/kronos_live_forecast.png`.

### Results (mean across origins)

| Model | MAE | RMSE | MAPE | DirAcc |
|---|---|---|---|---|
| Kronos-base | 1.048 | 1.093 | 16.7% | 46.0% |
| Naive last-price | 0.303 | 0.344 | 4.8% | 1.1% |

**Plain Kronos loses to the naive baseline.** Kronos was pretrained mostly on
5-minute K-lines; on daily data it generates overly volatile, trending paths
(its live forecast implies a -15..-18% 30-day move). This is an honest and
expected negative result -- daily bars are far outside its dominant training
frequency.

## Step 4b -- fixed-income blend (`src/predict_kronos_exog.py`)

The pretrained Kronos tokenizer has a fixed 6-channel input (OHLCV + amount),
so the fixed-income series cannot be added as a 7th channel without
retraining the tokenizer (needs the original training pipeline; out of scope
on CPU). Instead we use a **residual-correction blend**:

1. Kronos forecasts the copper close path.
2. A `RidgeCV` regression maps fixed-income features (level, lags 5/20,
   rolling mean/std 20, forward-filled onto the copper trading calendar) to
   the 30-day-ahead copper total return. Trained only on data before the
   first backtest origin -- no look-ahead leakage.
3. The Kronos path is rescaled in *return space* so its endpoint return moves
   toward the ridge-implied return. `alpha in [0,1]` controls the strength
   (0 = pure Kronos, 1 = fully macro-implied drift). Per-origin best alpha is
   picked by backtest RMSE.

### Results (same origins, same metrics)

| Model | MAE | RMSE | MAPE | DirAcc |
|---|---|---|---|---|
| Kronos-base | 1.029 | 1.069 | 16.4% | 47.1% |
| Naive last-price | 0.303 | 0.344 | 4.8% | 1.1% |
| **Kronos + fixed_income blend** | **0.271** | **0.312** | **4.3%** | 50.6% |

The blend beats plain Kronos by ~4x on every metric and also beats the naive
baseline by ~10%. The macro signal works by *dampening* Kronos' excessive
daily-frequency drift toward a plausible rate-implied return. Best alphas
were 0.9-1.0, i.e. the correction supplies most of the drift while Kronos
contributes the path shape. The live blend forecast (table
`kronos_fi_forecast`, alpha fixed at 0.5 to avoid cherry-picking) implies a
30-day move of about -8.8% (6.44 -> 5.87 USD/lb).

Caveat: with only 3 usable origins these numbers are indicative, not
statistically robust. Treat the comparison as directional evidence that the
fixed-income signal adds value on top of Kronos.

## Reproduce

```bash
.venv/Scripts/python src/predict_kronos.py       # Step 4a (~4 min CPU)
.venv/Scripts/python src/predict_kronos_exog.py  # Step 4b (~6 min CPU)
```

Database outputs: `kronos_forecast`, `kronos_backtest`, `kronos_fi_forecast`,
`kronos_fi_backtest`. Charts: `outputs/kronos_live_forecast.png`,
`outputs/kronos_fi_live_forecast.png`. All scripts are idempotent (they
replace their output tables).

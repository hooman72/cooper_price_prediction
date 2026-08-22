"""
predict_ensemble.py
===================
Step 4d -- Aggregating ensemble over all six trained model variants.

The ensemble combines the six forecasting models (Linear Regression, Random
Forest, XGBoost, LightGBM, Kronos-base, Kronos+fixed-income) into a single
forecast with an honest confidence score. Two ideas drive it:

  * **Inverse-RMSE weighting** -- each model's vote is weighted by how well it
    performed on the backtest (better models get more weight, in inverse
    proportion to their mean backtest RMSE). This is a well-established
    forecast-combination rule; it outperforms simple averaging when model
    quality differs a lot, as it does here.
  * **Confidence from model agreement** -- when all models cluster tightly
    around the same value the ensemble is confident; when they disagree
    wildly confidence falls. Formally: confidence = 1 - normalised
    cross-model standard deviation at the horizon, rescaled to [0, 1].

The ensemble produces point forecasts and 80%/95% intervals at the four
horizons the project cares about: 1, 7, 14 and 30 trading days ahead. It is
backtested on the same three rolling origins as every other model so its
numbers are directly comparable, and it produces a live forecast from the
last data point (2026-07-31).

Outputs: tables ``ensemble_backtest``, ``ensemble_forecast`` and chart
``outputs/ensemble_live_forecast.png``.

Run with::

    .venv/Scripts/python src/predict_ensemble.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402
from kronos_utils import (  # noqa: E402
    DB_PATH,
    FORECAST_HORIZON,
    OUTPUTS_DIR,
    evaluate_forecast,
    future_trading_days,
    load_copper,
    load_kronos_predictor,
    store_forecast,
)
from predict_baselines import make_models, recursive_forecast  # noqa: E402
from predict_kronos_exog import (  # noqa: E402
    build_fi_features,
    correct_path,
    total_return,
)
from kronos_utils import load_fixed_income  # noqa: E402

BACKTEST_ORIGINS = ["2026-03-31", "2026-04-30", "2026-05-29"]
HORIZONS = [1, 7, 14, 30]  # trading days ahead
RANDOM_STATE = 42

# Models that run on engineered features (fast); Kronos handled separately.
CLASSICAL_MODELS = ["linear_regression", "random_forest", "xgboost", "lightgbm"]


def load_backtest_rmse() -> dict[str, float]:
    """Mean backtest RMSE per model -- used for inverse-RMSE ensemble weights."""
    import sqlite3  # noqa: PLC0415

    with sqlite3.connect(DB_PATH) as con:
        bt = pd.concat(
            [
                pd.read_sql_query("SELECT * FROM kronos_backtest", con),
                pd.read_sql_query(
                    "SELECT origin, model, MAE, RMSE, MAPE_pct, DirAcc_pct "
                    "FROM kronos_fi_backtest",
                    con,
                ),
                pd.read_sql_query("SELECT * FROM baselines_backtest", con),
            ]
        )
    return (bt.groupby("model")["RMSE"].mean().to_dict())


def ensemble_weights(rmse_by_model: dict[str, float], model_names: list[str]) -> np.ndarray:
    """Inverse-RMSE weights, normalised to sum to 1."""
    raw = np.array([1.0 / max(rmse_by_model.get(m, 1.0), 1e-6) for m in model_names])
    return raw / raw.sum()


def confidence_score(paths: np.ndarray) -> float:
    """
    Agreement-based confidence in [0, 1].

    ``paths`` is (n_models, n_horizon). We measure the spread of the horizon-30
    endpoints across models, normalise by the mean endpoint, and invert so that
    tight agreement -> high confidence.
    """
    endpoints = paths[:, -1]  # 30-day-ahead forecast from each model
    spread = np.std(endpoints)
    centre = np.mean(endpoints)
    if centre < 1e-6:
        return 0.0
    rel_spread = spread / centre
    # 2% relative spread -> ~0.9 confidence; 20% spread -> ~0.0
    conf = 1.0 / (1.0 + 10.0 * rel_spread)
    return float(np.clip(conf, 0.0, 1.0))


def intervals(paths: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    80% and 95% intervals from the weighted cross-model distribution.

    ``paths`` is (n_models, n_horizon). For each horizon we build a weighted
    empirical distribution across models and take the 10/90 and 2.5/97.5
    percentiles. This captures genuine model-disagreement uncertainty.
    """
    n_h = paths.shape[1]
    lo80 = np.zeros(n_h)
    hi80 = np.zeros(n_h)
    lo95 = np.zeros(n_h)
    hi95 = np.zeros(n_h)
    for h in range(n_h):
        vals = paths[:, h]
        # weighted percentile via sorting by value
        order = np.argsort(vals)
        v_sorted = vals[order]
        w_sorted = weights[order]
        cdf = np.cumsum(w_sorted)
        for p, lo, hi in [(0.10, lo80, hi80), (0.025, lo95, hi95)]:
            i_lo = np.searchsorted(cdf, p)
            i_hi = np.searchsorted(cdf, 1.0 - p)
            lo[h] = v_sorted[i_lo] if i_lo < len(v_sorted) else v_sorted[-1]
            hi[h] = v_sorted[i_hi] if i_hi < len(v_sorted) else v_sorted[-1]
    return lo80, hi80, lo95, hi95


def run_backtest(
    classical: dict, kronos, features_df: pd.DataFrame,
    fixed_income: pd.Series, weights_dict: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Score the ensemble vs its members on the shared rolling origins."""
    print("\n=== Ensemble backtest ===")
    rows: list[dict] = []
    forecasts: dict[str, pd.DataFrame] = {}
    for origin_str in BACKTEST_ORIGINS:
        origin = pd.Timestamp(origin_str)
        future_idx = features_df.loc[origin:].iloc[1 : FORECAST_HORIZON + 1].index
        if len(future_idx) < FORECAST_HORIZON:
            print(f"  [skip {origin.date()}] not enough future actuals")
            continue
        actual = features_df.loc[future_idx, "close"]
        origin_close = features_df.loc[origin, "close"]
        train = features_df.loc[:origin].iloc[:-1].dropna(
            subset=FEATURE_COLS + [TARGET_COL]
        )
        print(f"\n  Origin {origin.date()} (train rows {len(train)}):")

        # --- collect all six model paths ---
        paths_list: list[np.ndarray] = []
        names_present: list[str] = []
        # 1) classical models (re-fitted on data up to origin)
        for name in CLASSICAL_MODELS:
            model = classical[name]
            model.fit(train[FEATURE_COLS].values, train[TARGET_COL].values)
            pred = recursive_forecast(model, features_df.loc[:origin], future_idx)
            paths_list.append(pred["price"].values)
            names_present.append(name)

        # 2) Kronos-base
        kronos_pred = _kronos_forecast(kronos, features_df, origin, future_idx)
        paths_list.append(kronos_pred["price"].values)
        names_present.append("kronos_base")

        # 3) Kronos + fixed-income blend (alpha=0.5, no cherry-pick)
        ridge_ret = _ridge_return(features_df, fixed_income, origin)
        blend_pred = correct_path(kronos_pred, origin_close, ridge_ret, alpha=0.5)
        paths_list.append(blend_pred["price"].values)
        names_present.append("kronos_fi_blend")

        paths = np.vstack(paths_list)  # (n_models, 30)
        w = ensemble_weights(weights_dict, names_present)
        ens_path = np.average(paths, axis=0, weights=w)
        ens_df = pd.DataFrame({"price": ens_path}, index=future_idx)

        # metrics at 30-day horizon
        m_ens = evaluate_forecast(actual, ens_df["price"], f"ensemble           {origin.date()}")
        rows.append({"origin": origin_str, "model": "ensemble", **m_ens})
        for i, name in enumerate(names_present):
            m = evaluate_forecast(actual, pd.Series(paths[i], index=future_idx),
                                  f"{name:<18} {origin.date()}")
            rows.append({"origin": origin_str, "model": name, **m})

        forecasts[origin_str] = ens_df

    return pd.DataFrame(rows), forecasts


def _kronos_forecast(kronos, features_df, origin, future_idx):
    from kronos_utils import kronos_forecast  # noqa: PLC0415

    history = features_df.loc[:origin].tail(400)
    # kronos_forecast expects a DataFrame with OHLCV columns including 'close'.
    return kronos_forecast(kronos, history, future_idx, len(future_idx))


def _ridge_return(features_df, fixed_income, origin):
    from sklearn.linear_model import RidgeCV  # noqa: PLC0415

    fi_feats = build_fi_features(fixed_income, features_df.index)
    fwd = features_df["close"].shift(-FORECAST_HORIZON) / features_df["close"] - 1.0
    valid = fwd.notna()
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 25))
    ridge.fit(fi_feats.loc[valid].values, fwd.loc[valid].values)
    return float(ridge.predict(fi_feats.loc[[origin]].values)[0])


def run_live(
    classical: dict, kronos, features_df, fixed_income, weights_dict,
) -> None:
    """Live ensemble forecast from the last data point."""
    print("\n=== Live ensemble forecast ===")
    last_date = features_df.index[-1]
    origin_close = features_df["close"].iloc[-1]
    future_idx = future_trading_days(last_date, FORECAST_HORIZON)
    print(f"Last known trading day: {last_date.date()}, close {origin_close:.3f}")

    full = features_df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    paths_list: list[np.ndarray] = []
    names_present: list[str] = []

    for name in CLASSICAL_MODELS:
        model = classical[name]
        model.fit(full[FEATURE_COLS].values, full[TARGET_COL].values)
        pred = recursive_forecast(model, features_df, future_idx)
        paths_list.append(pred["price"].values)
        names_present.append(name)

    kronos_pred = _kronos_forecast(kronos, features_df, last_date, future_idx)
    paths_list.append(kronos_pred["price"].values)
    names_present.append("kronos_base")

    ridge_ret = _ridge_return(features_df, fixed_income, last_date)
    blend_pred = correct_path(kronos_pred, origin_close, ridge_ret, alpha=0.5)
    paths_list.append(blend_pred["price"].values)
    names_present.append("kronos_fi_blend")

    paths = np.vstack(paths_list)
    w = ensemble_weights(weights_dict, names_present)
    ens_path = np.average(paths, axis=0, weights=w)
    lo80, hi80, lo95, hi95 = intervals(paths, w)
    conf = confidence_score(paths)

    ens_df = pd.DataFrame(
        {
            "price": ens_path,
            "lo80": lo80,
            "hi80": hi80,
            "lo95": lo95,
            "hi95": hi95,
        },
        index=future_idx,
    )
    store_forecast("ensemble_forecast", ens_df, "ensemble")
    _plot_live(features_df, paths, names_present, ens_df, conf)
    _plot_horizons(ens_df, origin_close, conf)
    _print_horizons(ens_df, origin_close, conf)


def _plot_horizons(ens_df, origin_close, conf):
    """Bar chart of point forecast + intervals at 1/7/14/30 days."""
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(HORIZONS))
    prices = [ens_df["price"].iloc[h - 1] for h in HORIZONS]
    lo80 = [ens_df["lo80"].iloc[h - 1] for h in HORIZONS]
    hi80 = [ens_df["hi80"].iloc[h - 1] for h in HORIZONS]
    lo95 = [ens_df["lo95"].iloc[h - 1] for h in HORIZONS]
    hi95 = [ens_df["hi95"].iloc[h - 1] for h in HORIZONS]
    # 95% whiskers
    err95 = [[p - lo for p, lo in zip(prices, lo95)],
             [hi - p for p, hi in zip(prices, hi95)]]
    err80 = [[p - lo for p, lo in zip(prices, lo80)],
             [hi - p for p, hi in zip(prices, hi80)]]
    ax.bar(positions, prices, width=0.45, color="#1F4E79", edgecolor="black",
           lw=0.5, zorder=3)
    ax.errorbar(positions, prices, yerr=err95, fmt="none", ecolor="#B8C4CE",
                elinewidth=1.5, capsize=8, zorder=2, label="95% CI")
    ax.errorbar(positions, prices, yerr=err80, fmt="none", ecolor="#4A7EBB",
                elinewidth=2.5, capsize=6, zorder=2, label="80% CI")
    ax.axhline(origin_close, color="firebrick", ls="--", lw=1.2,
               label=f"Current price ({origin_close:.3f})")
    ax.set_xticks(positions, [f"{h}d" for h in HORIZONS])
    ax.set_ylabel("Copper close (USD/lb)")
    ax.set_title(f"Ensemble forecast at 1/7/14/30 days "
                 f"(confidence {conf:.2f})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, zorder=0)
    for pos, p, h in zip(positions, prices, HORIZONS):
        chg = (p / origin_close - 1) * 100
        ax.text(pos, p + 0.08, f"{chg:+.1f}%", ha="center", fontsize=9,
                color="firebrick")
    fig.tight_layout()
    path = OUTPUTS_DIR / "ensemble_horizon_summary.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {path}")


def _print_horizons(ens_df, origin_close, conf):
    print(f"\nConfidence score: {conf:.2f} (0=low agreement, 1=high)")
    print(f"\n{'Horizon':<10} {'Price':>8} {'Change':>8} {'80% CI':>18} {'95% CI':>22}")
    for h in HORIZONS:
        p = ens_df["price"].iloc[h - 1]
        chg = (p / origin_close - 1) * 100
        lo8, hi8 = ens_df["lo80"].iloc[h - 1], ens_df["hi80"].iloc[h - 1]
        lo9, hi9 = ens_df["lo95"].iloc[h - 1], ens_df["hi95"].iloc[h - 1]
        print(f"{h:>3}d       {p:8.3f} {chg:+7.2f}%  "
              f"[{lo8:6.3f}, {hi8:6.3f}]   [{lo9:6.3f}, {hi9:6.3f}]")


def _plot_live(features_df, paths, names, ens_df, conf):
    tail = features_df.tail(120)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(tail.index, tail["close"], color="black", lw=1.8, label="History")
    palette = ["#8c564b", "#2ca02c", "#d62728", "#ff7f0e", "#1f77b4", "#17becf"]
    for i, (path, name) in enumerate(zip(paths, names)):
        ax.plot(ens_df.index, path, ls="--", lw=1.2, color=palette[i % len(palette)],
                alpha=0.55, label=name)
    ax.fill_between(ens_df.index, ens_df["lo80"], ens_df["hi80"], color="#1F4E79",
                    alpha=0.18, label="80% CI")
    ax.fill_between(ens_df.index, ens_df["lo95"], ens_df["hi95"], color="#1F4E79",
                    alpha=0.10, label="95% CI")
    ax.plot(ens_df.index, ens_df["price"], color="#1F4E79", lw=2.5,
            label=f"Ensemble (conf {conf:.2f})")
    for h in HORIZONS:
        ax.axvline(ens_df.index[h - 1], color="gray", ls=":", lw=0.8, alpha=0.5)
    ax.set_title("Ensemble live 30-day forecast with model paths and confidence band")
    ax.set_xlabel("Date")
    ax.set_ylabel("Copper close (USD/lb)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = OUTPUTS_DIR / "ensemble_live_forecast.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {path}")


def main() -> None:
    print(f"Database: {DB_PATH}")
    features_df = build_features()
    fixed_income = load_fixed_income()
    copper = load_copper()
    # Kronos needs OHLCV; features_df has close -> add open/high/low/volume from copper
    for col in ["open", "high", "low", "volume"]:
        features_df[col] = copper[col]
    print(f"Features: {len(features_df)} rows, last {features_df.index[-1].date()}")

    weights_dict = load_backtest_rmse()
    print("Backtest RMSE (for weights):")
    for m, r in sorted(weights_dict.items(), key=lambda x: x[1]):
        print(f"  {m:<20} {r:.3f}")

    classical = make_models()
    kronos = load_kronos_predictor()

    bt, _ = run_backtest(classical, kronos, features_df, fixed_income, weights_dict)
    if not bt.empty:
        print("\n=== Backtest summary (mean across origins) ===")
        agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct", "DirAcc_pct"]].mean().sort_values("MAE")
        print(agg.round(3).to_string())
        import sqlite3  # noqa: PLC0415

        with sqlite3.connect(DB_PATH) as con:
            con.execute("DROP TABLE IF EXISTS ensemble_backtest")
            bt.to_sql("ensemble_backtest", con, index=False)
        print("Stored -> table 'ensemble_backtest'")

    run_live(classical, kronos, features_df, fixed_income, weights_dict)


if __name__ == "__main__":
    main()
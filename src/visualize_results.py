"""
visualize_results.py
====================
Step 5 -- comparison visuals for the model evaluation report.

Reads ONLY from the database result tables (no model runs) and produces the
charts referenced by ``results.md``:

  1. ``fig_metric_comparison.png``   grouped bars: MAE / RMSE / MAPE for all
                                     seven model variants, averaged over the
                                     shared backtest origins.
  2. ``fig_forecast_paths.png``      every model's live 30-day forecast path
                                     against the last 120 days of history.
  3. ``fig_per_origin_mae.png``      per-origin MAE grouped by model -- shows
                                     regime sensitivity, not just the average.
  4. ``fig_directional_accuracy.png`` directional accuracy per model.
  5. ``fig_feature_importance.png``  feature importances (gain/impurity and
                                     |standardised coefficients|).
  6. ``fig_feature_correlation.png`` correlation heatmap of the engineered
                                     features vs. the next-day return target.

Run with::

    .venv/Scripts/python src/visualize_results.py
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
from kronos_utils import OUTPUTS_DIR, _connect, load_copper  # noqa: E402

# Display order + human labels for every model variant in the study.
MODEL_LABELS = {
    "naive_last": "Naive (last price)",
    "kronos_base": "Kronos-base",
    "kronos_fi_blend": "Kronos + fixed-income",
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
PALETTE = {
    "naive_last": "#9e9e9e",
    "kronos_base": "#1f77b4",
    "kronos_fi_blend": "#17becf",
    "linear_regression": "#8c564b",
    "random_forest": "#2ca02c",
    "xgboost": "#d62728",
    "lightgbm": "#ff7f0e",
}


def load_backtest_all() -> pd.DataFrame:
    """Merge the three backtest tables into one tidy frame."""
    with _connect() as con:
        bt_kronos = pd.read_sql_query("SELECT * FROM kronos_backtest", con)
        bt_fi = pd.read_sql_query(
            "SELECT origin, model, MAE, RMSE, MAPE_pct, DirAcc_pct FROM kronos_fi_backtest",
            con,
        )
        bt_base = pd.read_sql_query("SELECT * FROM baselines_backtest", con)
    bt = pd.concat([bt_kronos, bt_fi, bt_base], ignore_index=True)
    bt["model"] = bt["model"].replace({"kronos_base ": "kronos_base"})
    return bt


def load_live_forecasts() -> dict[str, pd.Series]:
    """Load every stored live forecast path, keyed by model."""
    paths: dict[str, pd.Series] = {}
    table_map = {
        "kronos_base": "kronos_forecast",
        "kronos_fi_blend": "kronos_fi_forecast",
        "linear_regression": "baseline_forecast_linear_regression",
        "random_forest": "baseline_forecast_random_forest",
        "xgboost": "baseline_forecast_xgboost",
        "lightgbm": "baseline_forecast_lightgbm",
    }
    with _connect() as con:
        for model, table in table_map.items():
            df = pd.read_sql_query(f"SELECT date, price FROM {table}", con)
            df["date"] = pd.to_datetime(df["date"])
            paths[model] = df.set_index("date")["price"]
    return paths


def fig_metric_comparison(bt: pd.DataFrame) -> None:
    agg = bt.groupby("model")[["MAE", "RMSE", "MAPE_pct"]].mean()
    agg = agg.reindex([m for m in MODEL_LABELS if m in agg.index])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, unit in zip(
        axes, ["MAE", "RMSE", "MAPE_pct"], ["USD/lb", "USD/lb", "%"]
    ):
        vals = agg[metric]
        bars = ax.bar(
            [MODEL_LABELS[m] for m in agg.index], vals,
            color=[PALETTE[m] for m in agg.index], edgecolor="black", linewidth=0.5,
        )
        ax.set_title(f"{metric} (lower is better)")
        ax.set_ylabel(f"{metric} [{unit}]" if unit != "%" else metric)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
    fig.suptitle("30-trading-day forecast error by model (mean over 3 backtest origins)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_metric_comparison.png", dpi=150)
    plt.close(fig)
    print("saved fig_metric_comparison.png")


def fig_forecast_paths(paths: dict[str, pd.Series]) -> None:
    copper = load_copper()
    tail = copper.tail(120)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(tail.index, tail["close"], color="black", linewidth=1.8,
            label="History (actual)")
    # Naive path: constant at the last close.
    last_close = copper["close"].iloc[-1]
    any_path = next(iter(paths.values()))
    ax.plot(any_path.index, np.full(len(any_path), last_close),
            color=PALETTE["naive_last"], linestyle=":", label=MODEL_LABELS["naive_last"])
    for model, path in paths.items():
        ax.plot(path.index, path.values, linestyle="--", linewidth=1.6,
                color=PALETTE[model], label=MODEL_LABELS[model], marker=".", markersize=3)
    ax.set_title("Live 30-trading-day copper forecasts, all models (from 2026-07-31)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Copper close (USD/lb)")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_forecast_paths.png", dpi=150)
    plt.close(fig)
    print("saved fig_forecast_paths.png")


def fig_per_origin_mae(bt: pd.DataFrame) -> None:
    piv = bt.pivot_table(index="origin", columns="model", values="MAE")
    piv = piv[[m for m in MODEL_LABELS if m in piv.columns]]
    ax = piv.plot(kind="bar", figsize=(12, 5.5),
                  color=[PALETTE[m] for m in piv.columns], edgecolor="black",
                  linewidth=0.5, rot=0)
    ax.set_title("MAE by backtest origin -- regime sensitivity")
    ax.set_xlabel("Backtest origin")
    ax.set_ylabel("MAE (USD/lb)")
    ax.legend([MODEL_LABELS[m] for m in piv.columns], fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_per_origin_mae.png", dpi=150)
    plt.close(fig)
    print("saved fig_per_origin_mae.png")


def fig_directional_accuracy(bt: pd.DataFrame) -> None:
    agg = bt.groupby("model")["DirAcc_pct"].mean().sort_values()
    agg = agg[[m for m in MODEL_LABELS if m in agg.index]]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh([MODEL_LABELS[m] for m in agg.index], agg.values,
                   color=[PALETTE[m] for m in agg.index], edgecolor="black",
                   linewidth=0.5)
    ax.axvline(50, color="red", linestyle="--", linewidth=1,
               label="Coin flip (50%)")
    for b, v in zip(bars, agg.values):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=9)
    ax.set_xlabel("Directional accuracy (%)")
    ax.set_title("Directional accuracy by model (higher is better; 50% = coin flip)")
    ax.set_xlim(0, max(70, agg.max() + 8))
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_directional_accuracy.png", dpi=150)
    plt.close(fig)
    print("saved fig_directional_accuracy.png")


def fig_feature_importance() -> None:
    with _connect() as con:
        imp = pd.read_sql_query("SELECT * FROM baselines_importance", con)
    models = [m for m in ["xgboost", "lightgbm", "random_forest", "linear_regression"]
              if m in imp["model"].unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5.5),
                             sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        sub = (imp[imp["model"] == model]
               .set_index("feature")["importance"].sort_values())
        sub.plot(kind="barh", ax=ax, color=PALETTE[model], edgecolor="black",
                 linewidth=0.4)
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Normalized importance")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Feature importances across classical models "
                 "(tree gain / |standardised coefficients|)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_feature_importance.png", dpi=150)
    plt.close(fig)
    print("saved fig_feature_importance.png")


def fig_feature_correlation() -> None:
    from features import FEATURE_COLS, TARGET_COL  # noqa: E402

    with _connect() as con:
        mf = pd.read_sql_query(
            "SELECT * FROM modeling_features", con, parse_dates=["date"]
        ).set_index("date")
    cols = FEATURE_COLS + [TARGET_COL]
    corr = mf[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation of engineered features and next-day return target")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_feature_correlation.png", dpi=150)
    plt.close(fig)
    print("saved fig_feature_correlation.png")


def fig_usd_backtest() -> None:
    """USD/IRR backtest: MAE by model, normalised MAPE comparison."""
    with _connect() as con:
        usd_bt = pd.read_sql_query("SELECT * FROM usd_backtest", con)
    agg = usd_bt.groupby("model")[["MAE", "MAPE_pct", "DirAcc_pct"]].mean()
    agg = agg.reindex([m for m in MODEL_LABELS if m in agg.index])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    bars = ax.bar([MODEL_LABELS[m] for m in agg.index], agg["MAE"],
                  color=[PALETTE[m] for m in agg.index], edgecolor="black", lw=0.5)
    ax.set_title("USD/IRR forecast MAE (lower is better)")
    ax.set_ylabel("MAE (rial)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, agg["MAE"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v / 1000:.0f}k",
                ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    bars = ax.bar([MODEL_LABELS[m] for m in agg.index], agg["DirAcc_pct"],
                  color=[PALETTE[m] for m in agg.index], edgecolor="black", lw=0.5)
    ax.axhline(50, color="red", ls="--", lw=1, label="Coin flip")
    ax.set_title("USD/IRR directional accuracy")
    ax.set_ylabel("Directional accuracy (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for b, v in zip(bars, agg["DirAcc_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9)
    fig.suptitle("USD/IRR 30-day forecast error by model "
                 "(mean over 3 backtest origins, rial-calendar)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_usd_backtest.png", dpi=150)
    plt.close(fig)
    print("saved fig_usd_backtest.png")


def fig_copper_irr_backtest() -> None:
    """Combined copper-in-IRR backtest: MAE by model pair (top 10 + naive)."""
    with _connect() as con:
        bt = pd.read_sql_query("SELECT * FROM copper_irr_backtest", con)
    agg = (bt.groupby(["model_copper", "model_usd"])[
               ["MAE", "MAPE_pct", "DirAcc_pct"]
           ].mean().sort_values("MAE"))
    top = agg.head(8).copy()
    if ("naive", "naive") in agg.index:
        top = pd.concat([top, agg.loc[["naive"]]])
    labels = [f"{c} + {u}" for c, u in top.index]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    colors = ["#9e9e9e" if "naive" in l else "#1F4E79" for l in labels]

    ax = axes[0]
    bars = ax.bar(labels, top["MAE"], color=colors, edgecolor="black", lw=0.5)
    ax.set_title("Copper-in-IRR combined MAE (lower is better)")
    ax.set_ylabel("MAE (rial/lb)")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, top["MAE"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v / 1e6:.2f}M",
                ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    bars = ax.bar(labels, top["DirAcc_pct"], color=colors, edgecolor="black", lw=0.5)
    ax.axhline(50, color="red", ls="--", lw=1, label="Coin flip")
    ax.set_title("Copper-in-IRR directional accuracy")
    ax.set_ylabel("Directional accuracy (%)")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for b, v in zip(bars, top["DirAcc_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9)
    fig.suptitle("Copper priced in IRR: combined two-leg forecast vs naive "
                 "(mean over 3 origins, USD/IRR calendar)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "fig_copper_irr_backtest.png", dpi=150)
    plt.close(fig)
    print("saved fig_copper_irr_backtest.png")


def main() -> None:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    bt = load_backtest_all()
    print(f"Backtest rows: {len(bt)} across {bt['model'].nunique()} models, "
          f"{bt['origin'].nunique()} origins")

    fig_metric_comparison(bt)
    fig_forecast_paths(load_live_forecasts())
    fig_per_origin_mae(bt)
    fig_directional_accuracy(bt)
    fig_feature_importance()
    fig_feature_correlation()
    fig_usd_backtest()
    fig_copper_irr_backtest()
    print(f"\nAll charts written to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()

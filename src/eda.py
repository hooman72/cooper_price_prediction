"""
eda.py
======
Step 2 -- Exploratory Data Analysis (EDA) of the copper market data.

The project brief (section 2) asks to: plot prices and volumes, examine the
overall behaviour of prices (trends, outliers, log-returns), and explain any
special points seen in the data. This script produces those charts from the
clean tables and prints a findings summary. Charts go to ``outputs/`` with an
``eda_`` prefix; the written narration lives in ``docs/eda_findings.md``.

Charts produced:

  eda_price_volume.png        close price + volume, full history
  eda_price_log.png           price with log-scale axis + 200-day SMA overlay
  eda_returns.png             daily returns series + distribution (histogram)
  eda_volatility.png          rolling 30d annualised volatility + std of returns
  eda_yearly.png              yearly median price + yearly return bars
  eda_month_seasonality.png   average monthly return + volatility by month
  eda_outliers.png            top-20 absolute daily returns marked on price
  eda_usd_fixedincome.png     USD/IRR (log) + fixed-income rate over time
  eda_correlation.png         correlation of copper return with macro series

Run with::

    python src/eda.py        # or .venv/Scripts/python src/eda.py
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

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def load_macro() -> tuple[pd.Series, pd.Series]:
    with _connect() as con:
        usd = pd.read_sql_query(
            "SELECT date, usd_price FROM usd_irr_clean ORDER BY date", con
        )
        fi = pd.read_sql_query(
            "SELECT date, weekly_return FROM fixed_income_clean ORDER BY date", con
        )
    usd["date"] = pd.to_datetime(usd["date"])
    fi["date"] = pd.to_datetime(fi["date"])
    return usd.set_index("date")["usd_price"], fi.set_index("date")["weekly_return"]


def eda_price_volume(copper: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(copper.index, copper["close"], color="steelblue", lw=0.9)
    ax1.set_ylabel("Close (USD/lb)")
    ax1.set_title("Copper futures close price and volume, 2001-2026 (clean data)")
    ax2.bar(copper.index, copper["volume"] / 1e3, color="indianred", width=1.5)
    ax2.set_ylabel("Volume (thousands)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_price_volume.png", dpi=150)
    plt.close(fig)
    print("saved eda_price_volume.png")


def eda_price_log(copper: pd.DataFrame) -> None:
    sma = copper["close"].rolling(200).mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(copper.index, copper["close"], color="steelblue", lw=0.8, label="Close")
    ax.plot(sma.index, sma, color="darkorange", lw=1.2, label="200-day SMA")
    ax.set_yscale("log")
    ax.set_ylabel("Close (USD/lb, log scale)")
    ax.set_title("Copper price on a log axis with 200-day moving average")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_price_log.png", dpi=150)
    plt.close(fig)
    print("saved eda_price_log.png")


def eda_returns(copper: pd.DataFrame) -> pd.DataFrame:
    ret = copper["close"].pct_change().dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(ret.index, ret * 100, color="teal", lw=0.6)
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set_title("Daily returns over time")
    ax1.set_ylabel("%")
    ax2.hist(ret * 100, bins=120, color="teal", edgecolor="white", lw=0.2)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_title(f"Distribution of daily returns "
                  f"(skew {ret.skew():.2f}, kurtosis {ret.kurt():.1f})")
    ax2.set_xlabel("%")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_returns.png", dpi=150)
    plt.close(fig)
    print("saved eda_returns.png")
    return ret


def eda_volatility(copper: pd.DataFrame, ret: pd.Series) -> None:
    vol = ret.rolling(30).std() * np.sqrt(252) * 100
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(vol.index, vol, color="purple", lw=0.9)
    ax.axhline(vol.median(), color="gray", ls="--", lw=0.8,
               label=f"median {vol.median():.1f}%")
    for crisis, label in [("2008-06-01", "GFC"), ("2020-03-01", "COVID"),
                          ("2022-02-01", "2022 war")]:
        d = pd.Timestamp(crisis)
        peak = vol.loc[d:d + pd.Timedelta(days=180)].max()
        ax.annotate(label, xy=(vol.loc[d:d + pd.Timedelta(days=180)].idxmax(), peak),
                    xytext=(10, 12), textcoords="offset points",
                    arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=9)
    ax.set_ylabel("30-day rolling volatility (annualised, %)")
    ax.set_title("Copper volatility clusters: crises stand out")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_volatility.png", dpi=150)
    plt.close(fig)
    print("saved eda_volatility.png")


def eda_yearly(copper: pd.DataFrame) -> None:
    yearly_close = copper["close"].resample("YE").median()
    yearly_ret = copper["close"].resample("YE").last().pct_change() * 100
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.bar(yearly_close.index.year, yearly_close, color="steelblue",
            edgecolor="black", lw=0.4)
    ax1.set_title("Median copper price by year")
    ax1.set_ylabel("USD/lb")
    colors = ["firebrick" if v < 0 else "seagreen" for v in yearly_ret.dropna()]
    ax2.bar(yearly_ret.dropna().index.year, yearly_ret.dropna(), color=colors,
            edgecolor="black", lw=0.4)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Yearly total return")
    ax2.set_ylabel("%")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_yearly.png", dpi=150)
    plt.close(fig)
    print("saved eda_yearly.png")


def eda_month_seasonality(ret: pd.Series) -> None:
    monthly = ret.groupby(ret.index.month)
    avg = monthly.mean() * 100
    std = monthly.std() * 100
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(avg.index - 0.18, avg, width=0.36, color="steelblue",
           edgecolor="black", lw=0.4, label="mean daily return")
    ax.bar(std.index + 0.18, std, width=0.36, color="goldenrod",
           edgecolor="black", lw=0.4, label="daily volatility")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("%")
    ax.set_title("Seasonality: average daily return and volatility by calendar month")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_month_seasonality.png", dpi=150)
    plt.close(fig)
    print("saved eda_month_seasonality.png")


def eda_outliers(copper: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
    top = ret.abs().nlargest(20)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(copper.index, copper["close"], color="steelblue", lw=0.8)
    sc = ax.scatter(top.index, copper.loc[top.index, "close"],
                    c=np.sign(ret.loc[top.index]), cmap="coolwarm", vmin=-1, vmax=1,
                    s=45, edgecolor="black", lw=0.6, zorder=5)
    ax.set_title("The 20 largest daily moves on the price series "
                 "(red = down day, blue = up day)")
    ax.set_ylabel("Close (USD/lb)")
    fig.colorbar(sc, ax=ax, label="direction", ticks=[-1, 1],
                 format=lambda v, _: "down" if v < 0 else "up")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_outliers.png", dpi=150)
    plt.close(fig)
    print("saved eda_outliers.png")
    return top


def eda_usd_fixedincome(usd: pd.Series, fi: pd.Series) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(usd.index, usd, color="darkred", lw=0.8)
    ax1.set_yscale("log")
    ax1.set_title("USD/IRR exchange rate (log scale)")
    ax1.set_ylabel("IRR per USD")
    ax2.plot(fi.index, fi, color="darkgreen", lw=0.8)
    ax2.set_title("Fixed-income (risk-free rate) series")
    ax2.set_ylabel("Weekly return")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_usd_fixedincome.png", dpi=150)
    plt.close(fig)
    print("saved eda_usd_fixedincome.png")


def eda_correlation(copper: pd.DataFrame, usd: pd.Series, fi: pd.Series) -> None:
    ret = copper["close"].pct_change()
    usd_ret = np.log(usd).diff().reindex(copper.index).ffill()
    fi_lvl = fi.reindex(copper.index).ffill()
    fi_chg = fi_lvl.diff()
    frame = pd.DataFrame({"copper_ret": ret, "usd_irr_ret": usd_ret,
                          "fi_change": fi_chg})
    corr = frame.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(3), corr.columns, rotation=20)
    ax.set_yticks(range(3), corr.columns)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Contemporaneous correlation (daily)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eda_correlation.png", dpi=150)
    plt.close(fig)
    print("saved eda_correlation.png")


def main() -> None:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    copper = load_copper()
    usd, fi = load_macro()
    print(f"copper: {len(copper)} rows, {copper.index.min().date()} -> "
          f"{copper.index.max().date()}")

    eda_price_volume(copper)
    eda_price_log(copper)
    ret = eda_returns(copper)
    eda_volatility(copper, ret)
    eda_yearly(copper)
    eda_month_seasonality(ret)
    top = eda_outliers(copper, ret)
    eda_usd_fixedincome(usd, fi)
    eda_correlation(copper, usd, fi)

    print("\n=== EDA summary numbers ===")
    print(f"close: min {copper['close'].min():.3f}, max {copper['close'].max():.3f}, "
          f"last {copper['close'].iloc[-1]:.3f}")
    print(f"daily return: mean {ret.mean()*100:.4f}%, std {ret.std()*100:.3f}%, "
          f"skew {ret.skew():.2f}, excess kurtosis {ret.kurt():.1f}")
    print(f"|return| > 5% days: {(ret.abs() > 0.05).sum()} "
          f"({(ret.abs() > 0.05).mean()*100:.1f}% of days)")
    print(f"annualised vol (full sample): {ret.std()*np.sqrt(252)*100:.1f}%")
    print("\nTop 10 absolute daily moves:")
    signed = ret.loc[top.index]
    for d, v in signed.abs().nlargest(10).items():
        print(f"  {d.date()}  {ret.loc[d]*100:+7.2f}%")


if __name__ == "__main__":
    main()

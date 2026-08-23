"""
features_extended.py
====================
Extended feature-engineering experiment for the copper-USD model.

The current ``src/features.py`` builds 17 features that the controlled
A/B/C comparison (``src/compare_feature_sets.py``) showed break even with
the original 13-feature set. This module builds a **rich candidate pool**
and runs time-series cross-validation to prune it to the subset that
actually predicts next-day return, so the production feature set is chosen
by evidence rather than by guess.

The candidate pool adds, on top of the current families:

  * **Longer horizons**: 10/20-day returns, 10/20-day volatility, 10/20-day
    deltas -- momentum and regime at slower frequencies.
  * **Technical indicators**: RSI(14), Bollinger %B, ATR(14), volume z-score
    -- classic commodity-trading signals that the current set omits.
  * **Lagged returns**: ret_1d shifted 1-5 days -- short-term autocorrelation.
  * **Intraday range features**: body, wick, range as % of close -- the
    current set uses only the close; OHLC structure carries information.

Selection method: forward-sequential selection with a LightGBM model under
walk-forward time-series CV (5 folds), scoring on validation MAE. Starting
from the current 17 features, each candidate is added only if it improves
mean CV MAE; the chosen set is the one with the lowest CV MAE. This is a
nested loop but the pool is small (~25 candidates) and LightGBM is fast.

Run with::

    .venv/Scripts/python src/features_extended.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402
from kronos_utils import DB_PATH, _connect, load_copper  # noqa: E402

# Current production features (the starting set for forward selection).
BASE_FEATURES = FEATURE_COLS.copy()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder's smoothing == EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _bollinger_pctb(close: pd.Series, window: int = 20) -> pd.Series:
    """Bollinger %B: position of close within the keltner band, [-1, 1]-ish."""
    ma = close.rolling(window).mean()
    sd = close.rolling(window).std()
    return (close - ma) / (2.0 * sd.replace(0.0, np.nan))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder), normalised by close for scale-freeness."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    return atr / close


def _volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    """Volume relative to its recent mean, in std units."""
    return (volume - volume.rolling(window).mean()) / volume.rolling(window).std().replace(0.0, np.nan)


def _intraday_features(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series) -> pd.DataFrame:
    """Body, upper/lower wick, range as fractions of close."""
    body = (c - o) / c
    upper_wick = (h - np.maximum(o, c)) / c
    lower_wick = (np.minimum(o, c) - l) / c
    rng = (h - l) / c
    return pd.DataFrame({
        "body_frac": body,
        "upper_wick_frac": upper_wick,
        "lower_wick_frac": lower_wick,
        "range_frac": rng,
    })


def build_candidate_pool() -> pd.DataFrame:
    """Build the full candidate feature frame on the copper calendar."""
    copper = load_copper()
    close = copper["close"]
    df = build_features()  # current 17 features + close/volume/target

    pool = pd.DataFrame(index=df.index)
    # Copy the base features so the frame is self-contained.
    for c in BASE_FEATURES:
        pool[c] = df[c]

    # --- longer-horizon price features ---
    pool["ret_10d"] = close.pct_change(10)
    pool["ret_20d"] = close.pct_change(20)
    pool["vol_10d"] = df["ret_1d"].rolling(10).std() * np.sqrt(252)
    pool["vol_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)
    for lag in (10, 20):
        pool[f"delta_{lag}d"] = close.diff(lag)

    # --- technical indicators ---
    pool["rsi_14"] = _rsi(close, 14)
    pool["boll_pctb"] = _bollinger_pctb(close, 20)
    pool["atr_14"] = _atr(copper["high"], copper["low"], close, 14)
    pool["vol_zscore_20"] = _volume_zscore(copper["volume"], 20)

    # --- lagged returns (short-term autocorrelation) ---
    for lag in (1, 2, 3, 5):
        pool[f"ret_1d_lag{lag}"] = df["ret_1d"].shift(lag)

    # --- intraday OHLC structure ---
    intr = _intraday_features(copper["open"], copper["high"], copper["low"], close)
    for c in intr.columns:
        pool[c] = intr[c]

    # moving-average distance at 50-day (longer trend)
    pool["ma_50d_dist"] = close / close.rolling(50).mean() - 1.0

    pool[TARGET_COL] = df[TARGET_COL]
    pool["close"] = close  # kept for index alignment / splits, not a feature
    return pool


CANDIDATE_COLS = [
    # longer horizons
    "ret_10d", "ret_20d", "vol_10d", "vol_20d", "delta_10d", "delta_20d",
    # technical indicators
    "rsi_14", "boll_pctb", "atr_14", "vol_zscore_20",
    # lagged returns
    "ret_1d_lag1", "ret_1d_lag2", "ret_1d_lag3", "ret_1d_lag5",
    # intraday
    "body_frac", "upper_wick_frac", "lower_wick_frac", "range_frac",
    # longer trend
    "ma_50d_dist",
]


def walk_forward_folds(
    index: pd.DatetimeIndex, n_folds: int = 5
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Time-series CV folds with an expanding training window.

    Returns (train_idx, val_idx) pairs. The data is split into n_folds+1
    equal blocks; fold k trains on blocks 0..k and validates on block k+1.
    No shuffling -- strictly chronological, so no look-ahead.
    """
    n = len(index)
    block = n // (n_folds + 1)
    folds: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    for k in range(n_folds):
        train_end = block * (k + 1)
        val_start = train_end
        val_end = min(val_start + block, n)
        if val_end <= val_start:
            continue
        tr = index[:train_end]
        va = index[val_start:val_end]
        folds.append((tr, va))
    return folds


def cv_mae(
    df: pd.DataFrame, feature_cols: list[str], n_folds: int = 5
) -> float:
    """Mean validation MAE of a LightGBM model under walk-forward CV."""
    from lightgbm import LGBMRegressor  # noqa: PLC0415

    sub = df.dropna(subset=feature_cols + [TARGET_COL])
    if len(sub) < 200:
        return float("inf")
    folds = walk_forward_folds(sub.index, n_folds=n_folds)
    if not folds:
        return float("inf")
    maes: list[float] = []
    model = LGBMRegressor(
        n_estimators=300, max_depth=-1, num_leaves=31, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, verbose=-1,
        random_state=42, n_jobs=-1,
    )
    for tr_idx, va_idx in folds:
        tr = sub.loc[tr_idx]
        va = sub.loc[va_idx]
        model.fit(tr[feature_cols].values, tr[TARGET_COL].values)
        pred = model.predict(va[feature_cols].values)
        # MAE of the predicted return vs actual next-day return.
        maes.append(float(np.mean(np.abs(pred - va[TARGET_COL].values))))
    return float(np.mean(maes))


def forward_select(
    df: pd.DataFrame, base: list[str], candidates: list[str], n_folds: int = 5
) -> tuple[list[str], list[tuple[str | None, float]]]:
    """
    Greedy forward selection: start from ``base``, add the candidate that
    most improves CV MAE, repeat until no candidate helps.

    Returns (selected_features, history) where history is the sequence of
    (added_feature, cv_mae) steps -- the first entry is (None, base_mae).
    """
    selected = base.copy()
    base_mae = cv_mae(df, selected, n_folds)
    history: list[tuple[str | None, float]] = [(None, base_mae)]
    print(f"  start: {len(selected)} features, CV MAE {base_mae:.6f}")

    remaining = [c for c in candidates if c not in selected]
    while remaining:
        # Score each candidate by the CV MAE it would yield if added.
        scored: list[tuple[float, str]] = []
        for cand in remaining:
            m = cv_mae(df, selected + [cand], n_folds)
            scored.append((m, cand))
        scored.sort()
        best_mae, best_cand = scored[0]
        if best_mae < history[-1][1] - 1e-6:  # strict improvement
            selected.append(best_cand)
            remaining.remove(best_cand)
            history.append((best_cand, best_mae))
            print(f"  +{best_cand:<18s} -> CV MAE {best_mae:.6f} "
                  f"(delta {best_mae - history[-2][1]:+.6f})")
        else:
            print(f"  stop: best remaining {best_cand} "
                  f"(MAE {best_mae:.6f}) does not improve")
            break
    return selected, history


def backward_eliminate(
    df: pd.DataFrame, selected: list[str], n_folds: int = 5
) -> tuple[list[str], list[tuple[str | None, float]]]:
    """
    Greedy backward elimination: repeatedly drop the feature whose removal
    most improves CV MAE, until no removal helps.

    Prunes features that were never earning their place (e.g. collinear
    macro levels). Returns (kept_features, history); history[0] is
    (None, starting_mae) and each subsequent entry is (dropped, mae_after).
    """
    kept = selected.copy()
    start_mae = cv_mae(df, kept, n_folds)
    history: list[tuple[str | None, float]] = [(None, start_mae)]
    print(f"  start: {len(kept)} features, CV MAE {start_mae:.6f}")

    while len(kept) > 1:
        scored: list[tuple[float, str]] = []
        for cand in kept:
            reduced = [c for c in kept if c != cand]
            m = cv_mae(df, reduced, n_folds)
            scored.append((m, cand))
        scored.sort()
        best_mae, worst_feat = scored[0]
        if best_mae < history[-1][1] - 1e-6:  # strict improvement by dropping
            kept.remove(worst_feat)
            history.append((worst_feat, best_mae))
            print(f"  -{worst_feat:<18s} -> CV MAE {best_mae:.6f} "
                  f"(delta {best_mae - history[-2][1]:+.6f})")
        else:
            print(f"  stop: dropping {worst_feat} "
                  f"(MAE {best_mae:.6f}) does not improve")
            break
    return kept, history


def main() -> None:
    import sqlite3  # noqa: PLC0415

    print("Building candidate feature pool ...")
    pool = build_candidate_pool()
    n_complete = pool.dropna(subset=BASE_FEATURES + CANDIDATE_COLS + [TARGET_COL]).shape[0]
    print(f"Pool: {len(pool)} rows, {len(BASE_FEATURES)} base + "
          f"{len(CANDIDATE_COLS)} candidates = {len(BASE_FEATURES) + len(CANDIDATE_COLS)} total")
    print(f"Complete rows (no NaN in any feature): {n_complete}")

    print("\n=== Forward selection (walk-forward CV, LightGBM) ===")
    selected, history = forward_select(pool, BASE_FEATURES, CANDIDATE_COLS, n_folds=5)

    print(f"\n=== Backward elimination (from the {len(selected)}-feature set) ===")
    kept, back_history = backward_eliminate(pool, selected, n_folds=5)

    print(f"\n=== Result ===")
    print(f"Base features ({len(BASE_FEATURES)}): {BASE_FEATURES}")
    added = [h[0] for h in history if h[0] is not None]
    print(f"Added by selection ({len(added)}): {added}")
    dropped = [h[0] for h in back_history if h[0] is not None]
    print(f"Dropped by elimination ({len(dropped)}): {dropped}")
    print(f"Final feature set ({len(kept)}): {kept}")
    print(f"CV MAE: base {history[0][1]:.6f} -> final {back_history[-1][1]:.6f} "
          f"({(back_history[-1][1] / history[0][1] - 1) * 100:+.2f}%)")

    out = pd.DataFrame([
        {"step": i, "added": h[0], "cv_mae": h[1],
         "n_features": len(BASE_FEATURES) + i}
        for i, h in enumerate(history)
    ] + [
        {"step": len(history) + i, "added": None, "dropped": h[0],
         "cv_mae": h[1], "n_features": len(selected) - i}
        for i, h in enumerate(back_history)
    ])
    with sqlite3.connect(DB_PATH) as con:
        con.execute("DROP TABLE IF EXISTS feature_selection_history")
        out.to_sql("feature_selection_history", con, index=False)
        con.execute("DROP TABLE IF EXISTS feature_selection_chosen")
        pd.DataFrame({"feature": kept}).to_sql(
            "feature_selection_chosen", con, index=False
        )
    print(f"\nStored -> tables 'feature_selection_history', "
          f"'feature_selection_chosen'")


if __name__ == "__main__":
    main()

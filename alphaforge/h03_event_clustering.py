"""H03: Hawkes-style event clustering conditioned on trade-based resilience."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.experiments import _new_model
from alphaforge.falsification import benjamini_hochberg, circular_shift_test
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.evaluation import summarize_oos_predictions, paired_oos_comparisons


def build_event_state_bars(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    decay_seconds: float = 300.0,
    resilience_window: int = 20,
    max_gap_seconds: float = 21600.0,
) -> pd.DataFrame:
    """Build clock-time event and resilience features from timestamped trades.

    The event score is an exponentially decaying excitation filter over trade
    counts (a Hawkes-style proxy, not a fitted Hawkes process). Resilience is
    proxied by volume per absolute return over a trailing window. It is not
    order-book depth or measured replenishment.
    """
    required = {"timestamp", "price", "size", "side"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if bar_seconds < 1 or decay_seconds <= 0 or resilience_window < 3 or max_gap_seconds < bar_seconds:
        raise ValueError("bar_seconds/decay_seconds must be positive and window >= 3")
    frame = trades.copy()
    if frame.empty:
        raise ValueError("No trades supplied")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    for column in ("price", "size", "side"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame["timestamp"].isna().any():
        raise ValueError("timestamp contains invalid values")
    if not np.isfinite(frame[["price", "size", "side"]].to_numpy(dtype=float)).all():
        raise ValueError("trade fields must be finite")
    frame = frame.sort_values("timestamp", kind="mergesort")
    max_gap = frame["timestamp"].diff().dt.total_seconds().max()
    if pd.notna(max_gap) and max_gap > max_gap_seconds:
        raise ValueError("trade timestamps contain a coverage gap above max_gap_seconds")
    if (frame["price"] <= 0).any() or (frame["size"] < 0).any():
        raise ValueError("Invalid price or size")
    if not frame["side"].isin([-1, 1]).all():
        raise ValueError("side must be +1 or -1")
    frame["bar"] = frame["timestamp"].dt.floor(f"{bar_seconds}s")
    frame["signed_volume"] = frame["size"] * frame["side"]
    grouped = frame.groupby("bar", sort=True)
    bars = grouped.agg(
        close=("price", "last"),
        volume=("size", "sum"),
        signed_volume=("signed_volume", "sum"),
        event_count=("side", "size"),
    )
    # Retain zero-event clock intervals; forward-filled close is a mark, not a trade.
    full_index = pd.date_range(bars.index.min(), bars.index.max(),
                               freq=f"{bar_seconds}s", tz="UTC")
    bars = bars.reindex(full_index)
    bars.index.name = "timestamp"
    bars["event_count"] = bars["event_count"].fillna(0.0)
    bars["volume"] = bars["volume"].fillna(0.0)
    bars["signed_volume"] = bars["signed_volume"].fillna(0.0)
    bars["close"] = bars["close"].ffill()
    bars["return_1"] = np.log(bars["close"]).diff().fillna(0.0)

    decay = float(np.exp(-bar_seconds / decay_seconds))
    counts = bars["event_count"].to_numpy(dtype=float)
    intensity = np.zeros(len(counts), dtype=float)
    for i, count in enumerate(counts):
        intensity[i] = count + (decay * intensity[i - 1] if i else 0.0)
    bars["event_intensity"] = intensity
    bars["event_intensity_surprise"] = (
        bars["event_intensity"] /
        (bars["event_intensity"].rolling(resilience_window, min_periods=3).mean() + 1e-12)
    )

    abs_return = bars["return_1"].abs()
    impact_proxy = (abs_return / bars["volume"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    rolling_impact = impact_proxy.rolling(resilience_window, min_periods=3).median()
    bars["liquidity_resilience_proxy"] = (
        rolling_impact / impact_proxy
    ).replace([np.inf, -np.inf], np.nan)
    bars["liquidity_resilience_proxy"] = bars["liquidity_resilience_proxy"].clip(0, 10)
    bars["intensity_x_resilience"] = (
        np.log1p(bars["event_intensity_surprise"].clip(lower=0)) *
        np.log1p(bars["liquidity_resilience_proxy"].clip(lower=0))
    )
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["momentum_20"] = bars["return_1"].rolling(20, min_periods=10).sum()
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    bars["ofi"] = bars["signed_volume"] / bars["volume"].replace(0, np.nan)
    return bars.replace([np.inf, -np.inf], np.nan)


def run_event_clustering_experiment(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    horizon: int = 1,
    n_splits: int = 5,
    min_train_bars: int = 50,
    decay_seconds: float = 300.0,
) -> tuple[pd.DataFrame, dict]:
    """Compare baseline, event-intensity and intensity×resilience models OOS."""
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("horizon, n_splits and min_train_bars must be positive")
    bars = build_event_state_bars(trades, bar_seconds, decay_seconds)
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    families = {
        "baseline": ["momentum_5", "momentum_20", "volatility_20"],
        "event_intensity": ["event_intensity_surprise", "momentum_5", "volatility_20"],
        "state_interaction": ["event_intensity_surprise", "liquidity_resilience_proxy",
                              "intensity_x_resilience", "momentum_5", "momentum_20",
                              "volatility_20"],
    }
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    first_test = n - n_splits * test_size
    if first_test <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    folds = purged_walk_forward_splits(n, n_splits=n_splits,
                                       test_size=test_size, embargo=horizon)
    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx].dropna(subset=["target"])
        test = bars.iloc[test_idx].dropna(subset=["target"])
        if len(train) < min_train_bars or test.empty:
            continue
        for family, columns in families.items():
            model = _new_model("ridge")
            model.fit(train[columns], train["target"])
            predicted = model.predict(test[columns])
            rows.extend({"timestamp": ts, "fold": fold_id, "family": family,
                         "prediction": float(pred), "target": float(actual)}
                        for ts, pred, actual in zip(test.index, predicted, test["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}
    summaries = summarize_oos_predictions(
        predictions, horizon=horizon, n_bootstrap=300,
        n_permutations=499, random_state=19,
    )
    paired = paired_oos_comparisons(
        predictions, baseline="baseline", horizon=horizon,
        n_bootstrap=300, random_state=19,
    )
    return predictions, {
        "status": "completed", "bars": n,
        "results": summaries,
        "paired_comparisons_vs_baseline": paired,
    }

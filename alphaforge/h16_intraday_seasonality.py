"""H16: Intraday seasonality-adjusted activity and liquidity shocks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from alphaforge.evaluation import paired_oos_comparisons, purged_walk_forward_splits, summarize_oos_predictions
from alphaforge.experiments import _new_model


def _trailing_robust_z_by_slot(values, slots, lookback_days, min_history_days):
    """Robust z-score against strictly prior observations in the same slot."""
    def transform(series):
        array = series.to_numpy(dtype=float)
        output = np.full(len(array), np.nan)
        for index, current in enumerate(array):
            if not np.isfinite(current):
                continue
            history = array[max(0, index - lookback_days):index]
            history = history[np.isfinite(history)]
            if len(history) < min_history_days:
                continue
            median = float(np.median(history))
            mad = float(np.median(np.abs(history - median)))
            scale = 1.4826 * mad
            if scale <= 1e-10:
                scale = float(np.std(history, ddof=1)) if len(history) > 1 else 0.0
            if scale <= 1e-10:
                scale = 1.0
            output[index] = (current - median) / scale
        return pd.Series(output, index=series.index)
    return values.groupby(slots, sort=False).transform(transform)


def build_intraday_seasonality_features(trades, *, bar_seconds=300, lookback_days=20, min_history_days=5, max_gap_seconds=21600):
    """Build clock-time bars with seasonal references from prior days only."""
    required = {"timestamp", "price", "size", "side"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if bar_seconds < 1 or 86400 % bar_seconds != 0:
        raise ValueError("bar_seconds must be a positive divisor of 86400")
    if lookback_days < 2 or not 1 <= min_history_days < lookback_days:
        raise ValueError("invalid seasonal lookback settings")
    if max_gap_seconds < bar_seconds:
        raise ValueError("max_gap_seconds must be at least one bar")
    frame = trades.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    for column in ("price", "size", "side"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.empty or frame["timestamp"].isna().any():
        raise ValueError("trades must be non-empty with valid timestamps")
    numeric = frame[["price", "size", "side"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("trade fields must be finite")
    if (frame["price"] <= 0).any() or (frame["size"] < 0).any():
        raise ValueError("price must be positive and size non-negative")
    if not frame["side"].isin([-1, 1]).all():
        raise ValueError("side must be +1 or -1")
    frame = frame.sort_values("timestamp", kind="mergesort")
    max_gap = frame["timestamp"].diff().dt.total_seconds().max()
    if pd.notna(max_gap) and max_gap > max_gap_seconds:
        raise ValueError("trade timestamps contain a coverage gap above max_gap_seconds")
    frame["bar"] = frame["timestamp"].dt.floor(f"{bar_seconds}s")
    frame["signed_size"] = frame["size"] * frame["side"]
    grouped = frame.groupby("bar", sort=True)
    bars = grouped.agg(close=("price", "last"), volume=("size", "sum"),
                       signed_volume=("signed_size", "sum"), event_count=("side", "size"))
    full_index = pd.date_range(bars.index.min().normalize(), bars.index.max(),
                               freq=f"{bar_seconds}s", tz="UTC")
    bars = bars.reindex(full_index)
    bars.index.name = "timestamp"
    for column in ("volume", "signed_volume", "event_count"):
        bars[column] = bars[column].fillna(0.0)
    bars["close"] = bars["close"].ffill()
    bars["return_1"] = np.log(bars["close"]).diff().fillna(0.0)
    bars["ofi"] = (bars["signed_volume"] / bars["volume"].replace(0, np.nan)).fillna(0.0)
    seconds = bars.index.hour * 3600 + bars.index.minute * 60 + bars.index.second
    bars["time_slot"] = (seconds // bar_seconds).astype(int)
    bars["tod_sin"] = np.sin(2 * np.pi * seconds / 86400)
    bars["tod_cos"] = np.cos(2 * np.pi * seconds / 86400)
    metrics = {
        "event_count": bars["event_count"], "volume": bars["volume"],
        "absolute_return": bars["return_1"].abs(), "absolute_ofi": bars["ofi"].abs(),
    }
    for name, values in metrics.items():
        bars[f"{name}_tod_z"] = _trailing_robust_z_by_slot(
            values, bars["time_slot"], lookback_days, min_history_days)
    bars["seasonal_liquidity_shock"] = bars["absolute_return_tod_z"] - bars["volume_tod_z"]
    bars["seasonal_flow_pressure"] = bars["ofi"] * bars["event_count_tod_z"].clip(-5, 5)
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["momentum_20"] = bars["return_1"].rolling(20, min_periods=10).sum()
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_intraday_seasonality_experiment(trades, *, bar_seconds=300, horizon=1,
                                        n_splits=5, min_train_bars=100,
                                        lookback_days=20, min_history_days=5,
                                        max_gap_seconds=21600):
    """Test whether activity surprises versus clock-time norms add OOS value."""
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("horizon, folds and minimum training size must be positive")
    bars = build_intraday_seasonality_features(
        trades, bar_seconds=bar_seconds, lookback_days=lookback_days,
        min_history_days=min_history_days, max_gap_seconds=max_gap_seconds)
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    baseline = ["momentum_5", "momentum_20", "volatility_20", "tod_sin", "tod_cos"]
    raw = baseline + ["ofi", "event_count_tod_z", "volume_tod_z"]
    seasonal = raw + ["absolute_return_tod_z", "absolute_ofi_tod_z",
                      "seasonal_liquidity_shock", "seasonal_flow_pressure"]
    families = {"baseline": baseline, "raw_activity": raw, "seasonality_adjusted": seasonal}
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1):
        train, test = bars.iloc[train_idx], bars.iloc[test_idx]
        for family, columns in families.items():
            fit = train.dropna(subset=["target"])
            valid = test.dropna(subset=["target"])
            if len(fit) < min_train_bars or valid.empty:
                continue
            model = _new_model("ridge")
            model.fit(fit[columns], fit["target"])
            pred = model.predict(valid[columns])
            rows.extend({"timestamp": ts, "fold": fold, "family": family,
                         "prediction": float(p), "target": float(y)}
                        for ts, p, y in zip(valid.index, pred, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}
    results = summarize_oos_predictions(predictions, horizon=horizon,
        n_bootstrap=300, n_permutations=499, random_state=19)
    paired = paired_oos_comparisons(predictions, baseline="baseline", horizon=horizon,
        n_bootstrap=300, random_state=19)
    return predictions, {"status": "completed", "bars": n, "bar_seconds": bar_seconds,
        "horizon_bars": horizon, "seasonal_lookback_days": lookback_days,
        "min_history_days": min_history_days, "max_gap_seconds": max_gap_seconds,
        "decision_time": "UTC bar close",
        "random_state": 19, "results": results,
        "paired_comparisons_vs_baseline": paired,
        "limitation": "UTC time-of-day controls for continuous markets; not an exchange-calendar model."}

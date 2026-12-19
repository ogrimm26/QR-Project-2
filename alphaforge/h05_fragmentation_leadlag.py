"""H05: Multi-venue lead-lag features; requires synchronised venue observations."""
from __future__ import annotations
import numpy as np
import pandas as pd


def build_fragmentation_leadlag_features(
    snapshots: pd.DataFrame, return_lag: int = 1, window: int = 60,
) -> pd.DataFrame:
    """Build venue dispersion and lagged cross-venue return features.

    Required columns: timestamp, venue, mid_price. Input must contain at least
    two venues. The output is timestamp-indexed; no single-venue fallback.
    """
    required = {"timestamp", "venue", "mid_price"}
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if return_lag < 1 or window < 10:
        raise ValueError("return_lag must be positive and window >= 10")
    frame = snapshots.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if (frame["mid_price"] <= 0).any():
        raise ValueError("mid_price must be positive")
    pivot = frame.pivot_table(index="timestamp", columns="venue",
                              values="mid_price", aggfunc="last").sort_index()
    if pivot.shape[1] < 2:
        raise ValueError("H05 requires at least two venues")
    returns = np.log(pivot).diff()
    result = pd.DataFrame(index=pivot.index)
    result["fragmentation"] = returns.rolling(window, min_periods=10).std().mean(axis=1)
    leader_signals = []
    for venue in returns.columns:
        others = returns.drop(columns=venue).mean(axis=1)
        leader_signals.append(returns[venue].shift(return_lag) * others)
    result["cross_venue_leadlag"] = pd.concat(leader_signals, axis=1).mean(axis=1)
    result["leadlag_fragmentation"] = (
        result["cross_venue_leadlag"] * result["fragmentation"])
    result["venue_dispersion"] = returns.std(axis=1)
    result["n_venues"] = returns.notna().sum(axis=1)
    return result.replace([np.inf, -np.inf], np.nan)

"""H13: Order-book depth replenishment after aggressive-flow shocks."""
from __future__ import annotations
import numpy as np
import pandas as pd


def build_replenishment_features(
    snapshots: pd.DataFrame, recovery_window: int = 10,
) -> pd.DataFrame:
    """Measure depth recovery conditional on signed aggressive flow.

    Required columns: timestamp, bid_depth, ask_depth, aggressive_flow.
    Depth is total displayed depth at a consistent distance from mid-price;
    callers must ensure units and sampling cadence are consistent.
    """
    required = {"timestamp", "bid_depth", "ask_depth", "aggressive_flow"}
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(f"H13 requires order-book depth and aggressive flow; missing {sorted(missing)}")
    if recovery_window < 2:
        raise ValueError("recovery_window must be >= 2")
    frame = snapshots.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if (frame[["bid_depth", "ask_depth"]] < 0).any().any():
        raise ValueError("depth cannot be negative")
    frame["total_depth"] = frame["bid_depth"] + frame["ask_depth"]
    frame["depth_change"] = frame["total_depth"].diff()
    shock = frame["aggressive_flow"].abs()
    baseline = shock.rolling(recovery_window, min_periods=2).median()
    frame["aggressive_flow_surprise"] = shock / (baseline + 1e-10)
    frame["replenishment_rate"] = (
        frame["depth_change"].rolling(recovery_window, min_periods=2).mean())
    frame["replenishment_after_flow"] = (
        frame["replenishment_rate"] * np.sign(frame["aggressive_flow"]))
    frame["depth_resilience"] = (
        frame["total_depth"] / (frame["total_depth"].rolling(
            recovery_window, min_periods=2).median() + 1e-10))
    return frame.replace([np.inf, -np.inf], np.nan)

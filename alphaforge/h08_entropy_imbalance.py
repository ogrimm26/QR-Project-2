"""H08: Entropy-conditioned order-book imbalance features."""
from __future__ import annotations
import numpy as np
import pandas as pd


def build_entropy_imbalance_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Require actual bid/ask depth and trade-sign entropy; no OHLCV proxy.

    Required columns: timestamp, bid_depth, ask_depth, sign_entropy.
    Optional: bid_price, ask_price. Depth must be non-negative.
    """
    required = {"timestamp", "bid_depth", "ask_depth", "sign_entropy"}
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(f"H08 requires order-book depth and sign entropy; missing {sorted(missing)}")
    frame = snapshots.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if (frame[["bid_depth", "ask_depth"]] < 0).any().any():
        raise ValueError("depth cannot be negative")
    total = frame["bid_depth"] + frame["ask_depth"]
    frame["queue_imbalance"] = (
        (frame["bid_depth"] - frame["ask_depth"]) / total.replace(0, np.nan))
    frame["entropy_imbalance"] = frame["queue_imbalance"] * frame["sign_entropy"]
    frame["low_entropy_imbalance"] = frame["queue_imbalance"].where(
        frame["sign_entropy"] <= np.log(2) * 0.5)
    frame["high_entropy_imbalance"] = frame["queue_imbalance"].where(
        frame["sign_entropy"] > np.log(2) * 0.5)
    if {"bid_price", "ask_price"} <= set(frame.columns):
        if (frame[["bid_price", "ask_price"]] <= 0).any().any():
            raise ValueError("quotes must be positive")
        frame["quoted_spread"] = frame["ask_price"] - frame["bid_price"]
    return frame.replace([np.inf, -np.inf], np.nan)

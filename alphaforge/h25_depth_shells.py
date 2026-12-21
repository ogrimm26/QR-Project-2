"""H25: causal feature extraction for disjoint Bybit L2 depth shells."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEPTH_SHELLS = ((1, 1), (2, 5), (6, 10), (11, 50), (51, 100))


def build_h25_depth_shell_features(book: pd.DataFrame) -> pd.DataFrame:
    """Return point-in-time shell features; incomplete shells remain missing."""
    required = {
        "alignment_timestamp_ms", "symbol", "book_valid", "mid_price",
        *(
            f"depth_shell_{lower}_{upper}_{suffix}"
            for lower, upper in DEPTH_SHELLS
            for suffix in ("bid_notional", "ask_notional", "imbalance")
        ),
    }
    missing = required.difference(book.columns)
    if missing:
        raise ValueError(f"H25 book data missing columns: {sorted(missing)}")
    if book.empty:
        raise ValueError("H25 book data must not be empty")

    frame = book.copy()
    timestamp = pd.to_numeric(frame["alignment_timestamp_ms"], errors="coerce")
    timestamp_values = timestamp.to_numpy(dtype=float)
    if timestamp.isna().any() or not np.isfinite(timestamp_values).all():
        raise ValueError("H25 alignment timestamps must be finite")
    if not np.equal(timestamp_values, np.floor(timestamp_values)).all():
        raise ValueError("H25 alignment timestamps must be integer milliseconds")
    frame["decision_timestamp_ms"] = timestamp.astype(np.int64)
    frame = frame.sort_values(
        ["symbol", "decision_timestamp_ms"], kind="mergesort"
    ).reset_index(drop=True)
    if frame.duplicated(["symbol", "decision_timestamp_ms"]).any():
        raise ValueError("H25 book samples must have unique symbol/timestamp keys")

    frame["book_valid"] = frame["book_valid"].astype(bool)
    frame["mid_price"] = pd.to_numeric(frame["mid_price"], errors="coerce")
    invalid = ~frame["book_valid"] | ~np.isfinite(frame["mid_price"])
    for lower, upper in DEPTH_SHELLS:
        name = f"depth_shell_{lower}_{upper}"
        for suffix in ("bid_notional", "ask_notional", "imbalance"):
            column = f"{name}_{suffix}"
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        shell_valid = (
            np.isfinite(frame[f"{name}_bid_notional"])
            & np.isfinite(frame[f"{name}_ask_notional"])
            & np.isfinite(frame[f"{name}_imbalance"])
        )
        frame.loc[invalid | ~shell_valid, f"{name}_imbalance"] = np.nan

    keep = [
        "symbol", "decision_timestamp_ms", "mid_price", "book_valid",
        *(
            f"depth_shell_{lower}_{upper}_imbalance"
            for lower, upper in DEPTH_SHELLS
        ),
    ]
    return frame.loc[:, keep].copy()

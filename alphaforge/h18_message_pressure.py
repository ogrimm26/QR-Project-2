"""H18: Message-traffic pressure features; requires classified order messages."""
from __future__ import annotations
import numpy as np
import pandas as pd

_REQUIRED = {"timestamp", "participant_class", "event_type", "side", "size"}


def build_message_pressure_features(events, *, bar_seconds=60, window=60, min_periods=20):
    """Build unexpected participant-class net pressure from order messages.

    side is +1 for bid/buy and -1 for ask/sell. event_type is aggressive,
    add or cancel. Aggressive and added liquidity have side-signed pressure;
    cancellations reverse sign. This is directional pressure, not executed
    volume. Participant class must be supplied by the data provider; HFT
    status is not inferred from message speed.
    """
    missing = _REQUIRED.difference(events.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if bar_seconds < 1 or window < 10 or not 5 <= min_periods <= window:
        raise ValueError("invalid bar or rolling-window settings")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["side"] = pd.to_numeric(frame["side"], errors="coerce")
    frame["size"] = pd.to_numeric(frame["size"], errors="coerce")
    if frame.empty or frame["timestamp"].isna().any():
        raise ValueError("events must be non-empty with valid timestamps")
    if not np.isfinite(frame[["side", "size"]].to_numpy(dtype=float)).all():
        raise ValueError("side and size must be finite")
    if not frame["side"].isin([-1, 1]).all() or (frame["size"] < 0).any():
        raise ValueError("side must be +/-1 and size non-negative")
    if not frame["event_type"].isin(["aggressive", "add", "cancel"]).all():
        raise ValueError("event_type must be aggressive, add or cancel")
    if frame["participant_class"].isna().any():
        raise ValueError("participant_class cannot be missing")
    frame["signed_pressure"] = frame["side"] * frame["size"]
    frame.loc[frame["event_type"] == "cancel", "signed_pressure"] *= -1
    frame["bar"] = frame["timestamp"].dt.floor(f"{bar_seconds}s")
    grouped = frame.groupby(["bar", "participant_class"], sort=True)["signed_pressure"].sum()
    wide = grouped.unstack("participant_class", fill_value=0.0)
    full_index = pd.date_range(wide.index.min(), wide.index.max(),
        freq=f"{bar_seconds}s", tz="UTC")
    wide = wide.reindex(full_index, fill_value=0.0)
    wide.index.name = "timestamp"
    output = pd.DataFrame(index=wide.index)
    for participant_class in wide.columns:
        label = str(participant_class).lower().replace(" ", "_")
        pressure = wide[participant_class]
        expected = pressure.shift(1).rolling(window, min_periods=min_periods).mean()
        scale = pressure.shift(1).rolling(window, min_periods=min_periods).std()
        output[f"{label}_net_pressure"] = pressure
        output[f"{label}_pressure_surprise"] = (pressure - expected) / (scale + 1e-10)
    return output.replace([np.inf, -np.inf], np.nan)

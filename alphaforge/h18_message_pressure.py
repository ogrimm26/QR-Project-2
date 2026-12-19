"""H18: Message-traffic pressure features; requires classified order messages."""
from __future__ import annotations

import numpy as np
import pandas as pd


_REQUIRED = {"timestamp", "participant_class", "event_type", "side"}


def build_message_pressure_features(
    events: pd.DataFrame,
    *,
    bar_seconds: int = 60,
    window: int = 60,
    min_periods: int = 20,
    max_gap_seconds: int = 3600,
) -> pd.DataFrame:
    """Build unexpected participant-class net pressure from order messages.

    Side is +1 for bid/buy and -1 for ask/sell. Aggressive and add events use
    side-signed size; cancel events reverse sign. Update events use signed
    size_delta, so increases and decreases in resting orders have opposite
    effects. Participant class must be provider-supplied; HFT status is not
    inferred from message speed.
    """
    missing = _REQUIRED.difference(events.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if (bar_seconds < 1 or window < 10 or not 5 <= min_periods <= window
            or max_gap_seconds < bar_seconds):
        raise ValueError("invalid bar, rolling-window or coverage-gap settings")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, errors="coerce"
    )
    frame["side"] = pd.to_numeric(frame["side"], errors="coerce")
    if "size" not in frame:
        frame["size"] = np.nan
    if "size_delta" not in frame:
        frame["size_delta"] = np.nan
    frame["size"] = pd.to_numeric(frame["size"], errors="coerce")
    frame["size_delta"] = pd.to_numeric(frame["size_delta"], errors="coerce")
    if frame.empty or frame["timestamp"].isna().any():
        raise ValueError("events must be non-empty with valid timestamps")
    if not frame["side"].isin([-1, 1]).all():
        raise ValueError("side must be +/-1")
    allowed = ["aggressive", "add", "cancel", "update"]
    if not frame["event_type"].isin(allowed).all():
        raise ValueError("event_type must be aggressive, add, cancel or update")
    update = frame["event_type"] == "update"
    ordinary = ~update
    if (
        not np.isfinite(frame.loc[ordinary, "size"].to_numpy(dtype=float)).all()
        or (frame.loc[ordinary, "size"] < 0).any()
    ):
        raise ValueError("aggressive/add/cancel size must be finite and non-negative")
    if not np.isfinite(frame.loc[update, "size_delta"].to_numpy(dtype=float)).all():
        raise ValueError("update events require finite signed size_delta")
    if frame["participant_class"].isna().any():
        raise ValueError("participant_class cannot be missing")

    frame = frame.sort_values("timestamp", kind="mergesort")
    max_gap = frame["timestamp"].diff().dt.total_seconds().max()
    if pd.notna(max_gap) and max_gap > max_gap_seconds:
        raise ValueError("message timestamps contain a coverage gap above max_gap_seconds")
    frame["signed_pressure"] = 0.0
    frame.loc[ordinary, "signed_pressure"] = (
        frame.loc[ordinary, "side"] * frame.loc[ordinary, "size"]
    )
    cancel = frame["event_type"] == "cancel"
    frame.loc[cancel, "signed_pressure"] *= -1
    frame.loc[update, "signed_pressure"] = (
        frame.loc[update, "side"] * frame.loc[update, "size_delta"]
    )
    frame["bar"] = frame["timestamp"].dt.floor(f"{bar_seconds}s")
    grouped = frame.groupby(
        ["bar", "participant_class"], sort=True
    )["signed_pressure"].sum()
    wide = grouped.unstack("participant_class", fill_value=0.0)
    full_index = pd.date_range(
        wide.index.min(), wide.index.max(), freq=f"{bar_seconds}s", tz="UTC"
    )
    wide = wide.reindex(full_index, fill_value=0.0)
    wide.index.name = "timestamp"
    output = pd.DataFrame(index=wide.index)
    for participant_class in wide.columns:
        label = str(participant_class).lower().replace(" ", "_")
        pressure = wide[participant_class]
        expected = pressure.shift(1).rolling(
            window, min_periods=min_periods
        ).mean()
        scale = pressure.shift(1).rolling(
            window, min_periods=min_periods
        ).std()
        scale = scale.where(scale > 1e-10)
        output[f"{label}_net_pressure"] = pressure
        output[f"{label}_pressure_surprise"] = (
            pressure - expected
        ) / scale
    return output.replace([np.inf, -np.inf], np.nan)

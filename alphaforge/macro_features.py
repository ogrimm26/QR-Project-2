"""Point-in-time macro feature construction for leakage-aware backtests."""
from __future__ import annotations

from bisect import insort
import numpy as np
import pandas as pd

_REQUIRED = {"date", "series_id", "value", "realtime_start"}


def build_macro_asof_panel(
    vintages: pd.DataFrame,
    decision_dates: pd.Series | list,
    *,
    transforms: tuple[str, ...] = ("level", "change", "yoy_pct_change"),
    yoy_periods: int | dict[str, int] = 12,
    spread_pairs: tuple[tuple[str, str], ...] = (
        ("DGS10", "DGS2"), ("DGS10", "DGS3MO"), ("BAA10Y", "AAA10Y")
    ),
) -> pd.DataFrame:
    """Build features using only vintages strictly available before each decision.

    Observation dates and release/vintage dates are distinct. The strict
    inequality is deliberate: date-only source metadata cannot establish
    intraday release ordering, so same-day releases are withheld.
    """
    missing = _REQUIRED.difference(vintages.columns)
    if missing:
        raise ValueError(f"vintages missing columns: {sorted(missing)}")
    if isinstance(yoy_periods, dict):
        if any(period < 1 for period in yoy_periods.values()):
            raise ValueError("all yoy_periods values must be positive")
    elif yoy_periods < 1:
        raise ValueError("yoy_periods must be positive")
    allowed = {"level", "change", "pct_change", "yoy_pct_change"}
    if not transforms or set(transforms).difference(allowed):
        raise ValueError(f"transforms must be selected from {sorted(allowed)}")
    frame = vintages[["date", "series_id", "value", "realtime_start"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    frame["realtime_start"] = pd.to_datetime(
        frame["realtime_start"], utc=True, errors="coerce"
    )
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    if frame[["date", "realtime_start"]].isna().any().any():
        raise ValueError("observation and real-time dates must be valid")
    if frame["series_id"].isna().any():
        raise ValueError("series_id must not be missing")
    dates = pd.DatetimeIndex(pd.to_datetime(decision_dates, utc=True, errors="coerce"))
    if dates.isna().any() or dates.empty:
        raise ValueError("decision_dates must be non-empty valid dates")
    dates = dates.drop_duplicates().sort_values()

    # Pre-index release events once. This avoids repeatedly filtering and
    # sorting the full vintage table for every market date.
    states = {}
    for series_id, group in frame.groupby("series_id", sort=True):
        group = group.sort_values(["realtime_start", "date"], kind="mergesort")
        observation_dates = pd.DatetimeIndex(group["date"].drop_duplicates().sort_values())
        date_to_index = {date: index for index, date in enumerate(observation_dates)}
        events = [
            (release, date_to_index[observation], float(value) if pd.notna(value) else np.nan)
            for observation, release, value in group[
                ["date", "realtime_start", "value"]
            ].itertuples(index=False, name=None)
        ]
        states[str(series_id)] = {
            "events": events,
            "cursor": 0,
            "values": np.full(len(observation_dates), np.nan),
            "valid_positions": [],
        }

    records = []
    for decision in dates:
        row = {"decision_date": decision}
        latest_values = {}
        for series_id, state in states.items():
            events = state["events"]
            cursor = state["cursor"]
            values = state["values"]
            valid_positions = state["valid_positions"]
            while cursor < len(events) and events[cursor][0] < decision:
                _, position, value = events[cursor]
                if np.isfinite(value):
                    values[position] = value
                    if position not in valid_positions:
                        insort(valid_positions, position)
                else:
                    values[position] = np.nan
                    if position in valid_positions:
                        valid_positions.remove(position)
                cursor += 1
            state["cursor"] = cursor
            if not valid_positions:
                continue
            latest = values[valid_positions[-1]]
            latest_values[series_id] = float(latest)
            if "level" in transforms:
                row[f"{series_id}__level"] = float(latest)
            if "change" in transforms:
                previous = values[valid_positions[-2]] if len(valid_positions) >= 2 else np.nan
                row[f"{series_id}__change"] = (
                    float(latest - previous) if np.isfinite(previous) else np.nan
                )
            if "pct_change" in transforms:
                previous = values[valid_positions[-2]] if len(valid_positions) >= 2 else np.nan
                row[f"{series_id}__pct_change"] = (
                    float(latest / previous - 1.0)
                    if np.isfinite(previous) and previous != 0 else np.nan
                )
            if "yoy_pct_change" in transforms:
                period = yoy_periods.get(series_id, 12) if isinstance(yoy_periods, dict) else yoy_periods
                position = len(valid_positions) - 1 - period
                previous = values[valid_positions[position]] if position >= 0 else np.nan
                row[f"{series_id}__yoy_pct_change"] = (
                    float(latest / previous - 1.0)
                    if np.isfinite(previous) and previous != 0 else np.nan
                )
        for left, right in spread_pairs:
            if left in latest_values and right in latest_values:
                row[f"{left}_{right}_spread"] = latest_values[left] - latest_values[right]
        records.append(row)
    return pd.DataFrame(records).sort_values("decision_date").reset_index(drop=True)


def build_macro_market_panel(
    vintages: pd.DataFrame,
    market_bars: pd.DataFrame,
    *,
    horizon: int = 1,
    price_column: str = "close",
    date_column: str = "date",
    transforms: tuple[str, ...] = ("level", "change", "yoy_pct_change"),
    yoy_periods: int | dict[str, int] = 12,
) -> pd.DataFrame:
    """Join point-in-time macro features to market bars and attach forward log returns."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if {date_column, price_column}.difference(market_bars.columns):
        raise ValueError(f"market_bars must contain {date_column!r} and {price_column!r}")
    market = market_bars[[date_column, price_column]].copy()
    market["decision_date"] = pd.to_datetime(
        market[date_column], utc=True, errors="coerce"
    )
    market[price_column] = pd.to_numeric(market[price_column], errors="coerce")
    if market.empty or market["decision_date"].isna().any():
        raise ValueError("market bars must contain valid dates")
    if market["decision_date"].duplicated().any():
        raise ValueError("market bars must have unique decision dates")
    if not np.isfinite(market[price_column].to_numpy(dtype=float)).all() or (
        market[price_column] <= 0
    ).any():
        raise ValueError("market prices must be finite and positive")
    market = market.sort_values("decision_date").reset_index(drop=True)
    market["target_forward_log_return"] = np.log(
        market[price_column].shift(-horizon) / market[price_column]
    )
    macro = build_macro_asof_panel(
        vintages, market["decision_date"], transforms=transforms,
        yoy_periods=yoy_periods,
    )
    return market.merge(macro, on="decision_date", how="left", validate="one_to_one")

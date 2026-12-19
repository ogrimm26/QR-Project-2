"""Execution-aware backtesting primitives shared across ALPHAFORGE experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_execution(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    prediction_col: str = "prediction",
    timestamp_col: str = "timestamp",
    price_col: str = "close",
    volume_col: str | None = "volume",
    execution_delay: int = 1,
    holding_period_bars: int = 1,
    position_mode: str = "sign",
    max_leverage: float = 1.0,
    neutral_threshold: float = 0.0,
    fee_bps: float = 1.0,
    half_spread_bps: float = 2.0,
    slippage_bps: float = 1.0,
    impact_coefficient_bps: float = 10.0,
    capital: float = 1_000_000.0,
    periods_per_year: int = 252,
) -> tuple[pd.DataFrame, dict]:
    """Simulate a single-asset close-to-close strategy with explicit costs.

    A prediction timestamp denotes the close at which the forecast becomes
    available. execution_delay=1 means it is first held over the following
    bar's close-to-close return. volume_col must be base-asset volume; when
    present, square-root impact is scaled by traded notional / bar notional.
    Impact is omitted when volume is unavailable, and the report flags this.

    Position modes are sign (unit long/short exposure) and linear (prediction
    magnitude clipped to max_leverage). Each forecast opens an equally weighted
    cohort held for holding_period_bars. Overlapping cohorts are netted into
    one portfolio position, with total gross exposure capped by max_leverage.
    """
    if execution_delay < 0 or holding_period_bars < 1 or max_leverage <= 0 or capital <= 0:
        raise ValueError(
            "delay must be non-negative; holding period, leverage and capital positive"
        )
    if position_mode not in {"sign", "linear"}:
        raise ValueError("position_mode must be 'sign' or 'linear'")
    costs = [fee_bps, half_spread_bps, slippage_bps, impact_coefficient_bps]
    if any(not np.isfinite(value) or value < 0 for value in costs):
        raise ValueError("cost assumptions must be finite and non-negative")
    if neutral_threshold < 0 or periods_per_year <= 0:
        raise ValueError("neutral_threshold must be non-negative and periods_per_year positive")
    if prediction_col not in predictions:
        raise ValueError(f"predictions must contain '{prediction_col}'")

    pred = predictions.copy()
    if timestamp_col in pred:
        pred[timestamp_col] = pd.to_datetime(pred[timestamp_col], utc=True)
        pred = pred.set_index(timestamp_col)
    elif isinstance(pred.index, pd.DatetimeIndex):
        pred.index = pd.to_datetime(pred.index, utc=True)
    else:
        raise ValueError("predictions need a timestamp column or DatetimeIndex")
    if pred.index.has_duplicates:
        raise ValueError("predictions must have unique timestamps")
    pred[prediction_col] = pd.to_numeric(pred[prediction_col], errors="coerce")
    pred = pred[[prediction_col]].sort_index()

    px = prices.copy()
    if timestamp_col in px:
        px[timestamp_col] = pd.to_datetime(px[timestamp_col], utc=True)
        px = px.set_index(timestamp_col)
    elif isinstance(px.index, pd.DatetimeIndex):
        px.index = pd.to_datetime(px.index, utc=True)
    else:
        raise ValueError("prices need a timestamp column or DatetimeIndex")
    if px.index.has_duplicates:
        raise ValueError("prices must have unique timestamps")
    if price_col not in px:
        raise ValueError(f"prices must contain '{price_col}'")
    px = px.sort_index()
    unmatched_predictions = pred.index.difference(px.index)
    if not unmatched_predictions.empty:
        raise ValueError(
            "prediction timestamps must be present in the price index; "
            f"unmatched timestamps: {len(unmatched_predictions)}"
        )
    px[price_col] = pd.to_numeric(px[price_col], errors="coerce")
    if (px[price_col].dropna() <= 0).any():
        raise ValueError("prices must be positive")
    if volume_col is not None and volume_col in px:
        px[volume_col] = pd.to_numeric(px[volume_col], errors="coerce")
        if (px[volume_col].dropna() < 0).any():
            raise ValueError("volume cannot be negative")
        has_volume = True
    else:
        has_volume = False

    frame = px[[price_col] + ([volume_col] if has_volume else [])].join(
        pred[[prediction_col]], how="left"
    )
    forecast = frame[prediction_col].where(
        frame[prediction_col].abs() > neutral_threshold, 0.0
    )
    if position_mode == "sign":
        desired = np.sign(forecast) * max_leverage
    else:
        desired = forecast.clip(-max_leverage, max_leverage)
    executed = desired.shift(execution_delay).fillna(0.0)
    frame["position"] = (
        executed.rolling(window=holding_period_bars, min_periods=1).sum()
        / holding_period_bars
    )
    frame["forward_return"] = frame[price_col].shift(-1) / frame[price_col] - 1.0
    frame["turnover"] = frame["position"].diff().abs()
    if len(frame):
        frame.iloc[0, frame.columns.get_loc("turnover")] = abs(frame["position"].iloc[0])
    frame["gross_pnl"] = frame["position"] * frame["forward_return"]
    if has_volume:
        bar_notional = frame[volume_col] * frame[price_col]
        traded_notional = frame["turnover"] * capital
        frame["participation"] = traded_notional / bar_notional.replace(0, np.nan)
        impact = impact_coefficient_bps * np.sqrt(frame["participation"].clip(lower=0))
        impact = impact.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        frame["participation"] = np.nan
        impact = pd.Series(0.0, index=frame.index)
    frame["impact_bps"] = impact
    frame["cost_bps"] = fee_bps + half_spread_bps + slippage_bps + impact
    frame["cost_pnl"] = frame["turnover"] * frame["cost_bps"] / 10_000
    frame["net_pnl"] = frame["gross_pnl"] - frame["cost_pnl"]
    frame = frame.iloc[:-1].copy()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["forward_return", "gross_pnl", "net_pnl"]
    )
    if frame.empty:
        return frame, {"status": "insufficient_data", "observations": 0}

    net = frame["net_pnl"]
    gross = frame["gross_pnl"]
    volatility = net.std(ddof=1)
    sharpe = (
        np.sqrt(periods_per_year) * net.mean() / volatility
        if len(net) > 1 and volatility > 0 else np.nan
    )
    wealth = (1 + net).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    metrics = {
        "status": "completed",
        "observations": len(frame),
        "gross_return": float((1 + gross).prod() - 1),
        "net_return": float(wealth.iloc[-1] - 1),
        "annualised_sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": float(drawdown.min()),
        "mean_turnover": float(frame["turnover"].mean()),
        "total_turnover": float(frame["turnover"].sum()),
        "mean_cost_bps_per_turnover": float(frame["cost_bps"].mean()),
        "total_cost_return": float(frame["cost_pnl"].sum()),
        "mean_absolute_exposure": float(frame["position"].abs().mean()),
        "fraction_in_market": float((frame["position"] != 0).mean()),
        "mean_participation": (
            float(frame["participation"].replace([np.inf, -np.inf], np.nan).dropna().mean())
            if has_volume else np.nan
        ),
        "impact_modelled": has_volume,
        "execution_delay_bars": int(execution_delay),
        "holding_period_bars": int(holding_period_bars),
        "position_mode": position_mode,
        "capital": float(capital),
    }
    frame["equity_curve"] = (1 + frame["net_pnl"]).cumprod()
    return frame, metrics

"""Causal feature construction for timestamped trade and daily-bar data."""
from __future__ import annotations
import numpy as np
import pandas as pd

_EPS = 1e-12

def _rolling_entropy(signs: pd.Series, window: int) -> pd.Series:
    """Shannon entropy of {-1,+1} trade signs, in nats; causal trailing window."""
    def entropy(x):
        p = np.mean(x > 0)
        q = 1.0 - p
        terms = [v * np.log(v) for v in (p, q) if v > 0]
        return -float(sum(terms))
    return signs.rolling(window, min_periods=window).apply(entropy, raw=True)

def trade_features(trades: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """Build trailing features from columns timestamp, price, size, side (+1/-1).

    Rows must be sorted chronologically. A feature at t uses current and prior
    observations only. Forward labels are deliberately not created here.
    """
    required = {"timestamp", "price", "size", "side"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if window < 3:
        raise ValueError("window must be >= 3")
    df = trades.sort_values("timestamp").copy()
    if (df["price"] <= 0).any() or (df["size"] < 0).any():
        raise ValueError("price must be positive and size non-negative")
    if not df["side"].isin([-1, 1]).all():
        raise ValueError("side must contain only -1 and +1")
    df["log_return"] = np.log(df["price"]).diff()
    signed_volume = df["side"] * df["size"]
    df["signed_flow"] = signed_volume
    df["ofi"] = signed_volume.rolling(window, min_periods=window).sum() / (
        df["size"].rolling(window, min_periods=window).sum() + _EPS
    )
    df["sign_entropy"] = _rolling_entropy(df["side"], window)
    df["entropy_innovation"] = df["sign_entropy"] - df["sign_entropy"].rolling(
        window, min_periods=window
    ).mean()
    flow = signed_volume.rolling(window, min_periods=window).sum()
    impact = df["log_return"].rolling(window, min_periods=window).sum()
    df["impact_per_flow"] = impact / (flow.abs() + _EPS)
    df["flow_intensity"] = df["size"].rolling(window, min_periods=window).sum()
    df["liquidity_volatility"] = df["log_return"].rolling(
        window, min_periods=window
    ).std()
    return df

def daily_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Causal daily OHLCV features; expects date, open, high, low, close, volume."""
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = bars.sort_values("date").copy()
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (df["volume"] < 0).any():
        raise ValueError("volume must be non-negative")
    ret = np.log(df["close"]).diff()
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["log_return"] = ret
    df["realised_vol_20"] = ret.rolling(20, min_periods=20).std() * np.sqrt(252)
    df["range_pct"] = true_range / df["close"]
    df["amihud_proxy"] = ret.abs() / (df["close"] * df["volume"] + _EPS)
    df["volume_surprise"] = np.log1p(df["volume"]) - np.log1p(df["volume"]).rolling(
        20, min_periods=20
    ).mean()
    df["liquidity_volatility"] = df["amihud_proxy"].rolling(
        20, min_periods=20
    ).std()
    return df

def forward_return(close: pd.Series, horizon: int = 1) -> pd.Series:
    """Forward log return; keep separate from features and only use as label."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return np.log(close.shift(-horizon) / close)

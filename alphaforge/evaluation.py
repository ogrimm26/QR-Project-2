"""Leakage-aware evaluation primitives for research experiments."""
from __future__ import annotations
import numpy as np
import pandas as pd

def purged_walk_forward_splits(n_samples: int, n_splits: int = 5,
                               test_size: int | None = None,
                               embargo: int = 0):
    """Yield expanding train/test index arrays with a post-test embargo."""
    if n_samples < 10 or n_splits < 1 or embargo < 0:
        raise ValueError("invalid split configuration")
    if test_size is None:
        test_size = max(1, n_samples // (n_splits + 2))
    first_test = n_samples - n_splits * test_size
    if first_test <= 0:
        raise ValueError("not enough observations for requested folds")
    for fold in range(n_splits):
        start = first_test + fold * test_size
        stop = min(n_samples, start + test_size)
        train_stop = max(0, start - embargo)
        if train_stop:
            yield np.arange(0, train_stop), np.arange(start, stop)

def information_coefficient(prediction: pd.Series, forward_return: pd.Series,
                             method: str = "spearman") -> float:
    """Correlation on aligned, non-missing observations."""
    aligned = pd.concat([prediction.rename("p"), forward_return.rename("r")], axis=1).dropna()
    if len(aligned) < 3:
        return float("nan")
    return float(aligned["p"].corr(aligned["r"], method=method))

def strategy_metrics(signal: pd.Series, forward_return: pd.Series,
                     cost_bps: float = 5.0, periods_per_year: int = 252) -> dict:
    """Lagged signal PnL with turnover costs; diagnostic, not capacity modelling."""
    if cost_bps < 0 or periods_per_year <= 0:
        raise ValueError("invalid cost or annualisation parameter")
    frame = pd.concat([signal.rename("signal"), forward_return.rename("ret")], axis=1).dropna()
    if len(frame) < 3:
        return {"observations": len(frame), "sharpe": np.nan, "net_return": np.nan,
                "turnover": np.nan, "max_drawdown": np.nan}
    position = frame["signal"].shift(1).fillna(0.0).clip(-1, 1)
    turnover = position.diff().abs().fillna(position.abs())
    net = position * frame["ret"] - turnover * cost_bps / 10_000
    vol = net.std(ddof=1)
    sharpe = np.sqrt(periods_per_year) * net.mean() / vol if vol > 0 else np.nan
    wealth = (1 + net).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {"observations": len(frame), "sharpe": float(sharpe),
            "net_return": float(wealth.iloc[-1] - 1),
            "turnover": float(turnover.mean()),
            "max_drawdown": float(drawdown.min())}

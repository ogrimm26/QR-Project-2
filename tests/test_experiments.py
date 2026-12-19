import numpy as np
import pandas as pd
import pytest
from alphaforge.experiments import aggregate_trade_bars

def make_trades():
    n = 300
    rng = np.random.default_rng(7)
    timestamps = pd.date_range("2025-01-01", periods=n, freq="10s", tz="UTC")
    sides = np.where(np.arange(n) % 4 == 0, 1, -1)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    return pd.DataFrame({"timestamp": timestamps, "price": prices,
                         "size": rng.uniform(.01, 1, n), "side": sides})

def test_aggregation_entropy_bounds_and_ofi_bounds():
    bars = aggregate_trade_bars(make_trades(), bar_seconds=60)
    assert bars["sign_entropy"].between(0, np.log(2) + 1e-10).all()
    assert bars["ofi"].dropna().between(-1, 1).all()

def test_aggregation_rejects_invalid_trade_side():
    trades = make_trades()
    trades.loc[0, "side"] = 0
    with pytest.raises(ValueError):
        aggregate_trade_bars(trades)

def test_trade_aggregation_is_sorted_and_reproducible():
    trades = make_trades()
    first = aggregate_trade_bars(trades, 60)
    second = aggregate_trade_bars(trades.sample(frac=1, random_state=4), 60)
    pd.testing.assert_frame_equal(first, second)

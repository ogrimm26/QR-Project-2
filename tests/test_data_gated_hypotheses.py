import numpy as np
import pandas as pd
import pytest

from alphaforge.h05_fragmentation_leadlag import build_fragmentation_leadlag_features
from alphaforge.h08_entropy_imbalance import build_entropy_imbalance_features
from alphaforge.h13_liquidity_replenishment import build_replenishment_features


def test_h05_requires_multiple_venues_and_builds_dispersion():
    ts = pd.date_range("2026-01-01", periods=80, freq="min", tz="UTC")
    frame = pd.DataFrame({
        "timestamp": np.tile(ts, 2), "venue": ["A"] * 80 + ["B"] * 80,
        "mid_price": np.r_[100*np.exp(np.cumsum(np.random.default_rng(1).normal(0,.001,80))),
                           100*np.exp(np.cumsum(np.random.default_rng(2).normal(0,.001,80)))],
    })
    result = build_fragmentation_leadlag_features(frame)
    assert {"fragmentation", "cross_venue_leadlag"} <= set(result)
    with pytest.raises(ValueError):
        build_fragmentation_leadlag_features(frame[frame.venue == "A"])


def test_h08_requires_real_depth_and_entropy():
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=4, freq="min"),
                          "bid_depth": [10, 11, 9, 12], "ask_depth": [8, 9, 10, 8],
                          "sign_entropy": [.2, .3, .4, .1]})
    result = build_entropy_imbalance_features(frame)
    assert result.queue_imbalance.between(-1, 1).all()
    with pytest.raises(ValueError):
        build_entropy_imbalance_features(frame.drop(columns="bid_depth"))


def test_h13_replenishment_requires_depth_and_flow():
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=8, freq="s"),
                          "bid_depth": np.arange(8)+10, "ask_depth": np.arange(8)+12,
                          "aggressive_flow": [1, -1, 3, 1, -2, 1, 2, -1]})
    result = build_replenishment_features(frame)
    assert "replenishment_after_flow" in result
    assert result.total_depth.ge(0).all()

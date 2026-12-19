import numpy as np
import pandas as pd

from alphaforge.h01_liquidity_recovery import build_recovery_asymmetry_features
from alphaforge.h09_shock_recovery import build_recovery_half_life_features


def _trades(n_bars=240, seed=91):
    rng = np.random.default_rng(seed)
    rows = []
    price = 100.0
    start = pd.Timestamp("2026-01-01", tz="UTC")
    for bar in range(n_bars):
        for _ in range(12):
            side = int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.2, 0.8))
            price *= np.exp(rng.normal(0, .0003) + side * size * .00003)
            rows.append((start + pd.Timedelta(seconds=bar * 60 + int(rng.integers(0, 59))),
                         price, size, side))
    return pd.DataFrame(rows, columns=["timestamp", "price", "size", "side"])


def test_h01_recovery_features_are_causal_and_finite_where_defined():
    trades = _trades()
    prefix = trades[trades.timestamp < trades.timestamp.iloc[120 * 12].floor("min")]
    kwargs = {"shock_window": 30, "recovery_window": 10}
    first = build_recovery_asymmetry_features(prefix, **kwargs)
    full = build_recovery_asymmetry_features(trades, **kwargs)
    pd.testing.assert_frame_equal(first, full.loc[first.index], check_freq=False)
    assert {"recovery_progress", "recovery_asymmetry"} <= set(full)
    assert np.isfinite(full["recovery_progress"].dropna()).all()


def test_h09_half_life_is_nonnegative_and_causal():
    trades = _trades()
    kwargs = {"shock_window": 30, "max_recovery_bars": 20}
    features = build_recovery_half_life_features(trades, **kwargs)
    assert {"recovery_half_life", "half_life_proxy", "recovery_progress"} <= set(features)
    assert features["recovery_half_life"].dropna().ge(0).all()
    cutoff = trades.timestamp.iloc[120 * 12].floor("min")
    prefix = build_recovery_half_life_features(
        trades[trades.timestamp < cutoff], **kwargs)
    pd.testing.assert_frame_equal(prefix, features.loc[prefix.index], check_freq=False)

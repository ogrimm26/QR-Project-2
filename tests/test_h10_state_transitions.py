import numpy as np
import pandas as pd

from alphaforge.h10_state_transitions import (
    build_state_transition_features,
    run_state_transition_experiment,
)


def _trades(n_bars=520, seed=101):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-04-01", tz="UTC")
    for bar in range(n_bars):
        regime = (bar // 65) % 2
        count = int(rng.poisson(14 if regime else 5)) + 1
        for _ in range(count):
            side = int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.4, 0.45))
            shock_scale = 0.0002 if regime else 0.00007
            price *= np.exp(rng.normal(0, shock_scale) + side * size * 0.000008)
            timestamps.append(start + pd.Timedelta(
                seconds=bar * 60 + int(rng.integers(0, 59))))
            prices.append(price)
            sizes.append(size)
            sides.append(side)
    return pd.DataFrame({"timestamp": timestamps, "price": prices,
                         "size": sizes, "side": sides})


def test_state_features_are_bounded_and_transitions_detected():
    bars = build_state_transition_features(
        _trades(180), state_window=30, transition_window=30, min_periods=10)
    assert bars["market_state"].dropna().between(0, 7).all()
    assert bars["state_transition"].isin([0.0, 1.0]).all()
    assert bars["state_transition"].sum() > 0
    assert bars["state_transition_distance"].dropna().between(0, 3).all()
    first_valid = bars["state_age"].first_valid_index()
    assert bars.loc[first_valid, "state_age"] == 1


def test_state_features_are_prefix_causal():
    trades = _trades(180)
    cutoff = trades["timestamp"].iloc[len(trades) // 2].floor("min")
    prefix_trades = trades[trades["timestamp"] < cutoff]
    kwargs = {"state_window": 30, "transition_window": 30, "min_periods": 10}
    prefix = build_state_transition_features(prefix_trades, **kwargs)
    combined = build_state_transition_features(trades, **kwargs)
    pd.testing.assert_frame_equal(
        prefix, combined.loc[prefix.index, prefix.columns], check_freq=False
    )


def test_h10_walk_forward_compares_levels_and_transitions():
    predictions, report = run_state_transition_experiment(
        _trades(), n_splits=3, min_train_bars=40,
        state_window=40, transition_window=40)
    assert report["status"] == "completed"
    assert set(predictions["family"]) == {
        "baseline", "state_levels", "state_transitions"
    }
    assert all("bh_q_value" in row for row in report["results"])


def test_invalid_state_windows_are_rejected():
    try:
        build_state_transition_features(_trades(40), state_window=8)
    except ValueError as exc:
        assert "windows" in str(exc)
    else:
        raise AssertionError("invalid window accepted")

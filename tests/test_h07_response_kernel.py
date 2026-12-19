import numpy as np
import pandas as pd

from alphaforge.h07_response_kernel import (
    build_response_kernel_features,
    run_response_kernel_experiment,
)


def _trades(n_bars=520, seed=73):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-03-01", tz="UTC")
    previous_flow = 0.0
    for bar in range(n_bars):
        count = int(rng.poisson(10)) + 1
        for event in range(count):
            side = int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.4, 0.35))
            # Small persistent response to signed flow, plus noise.
            price *= np.exp(0.000015 * side * size + rng.normal(0, 0.00008))
            timestamps.append(start + pd.Timedelta(
                seconds=bar * 60 + int(rng.integers(0, 59))))
            prices.append(price)
            sizes.append(size)
            sides.append(side)
    return pd.DataFrame({"timestamp": timestamps, "price": prices,
                         "size": sizes, "side": sides})


def test_kernel_features_have_expected_shape_and_finite_values():
    bars = build_response_kernel_features(
        _trades(180), kernel_lags=5, estimation_window=40, min_periods=20)
    columns = [f"kernel_lag_{lag}" for lag in range(5)]
    assert set(columns).issubset(bars.columns)
    assert bars["kernel_energy"].notna().sum() > 0
    assert bars["kernel_peak_lag"].dropna().between(0, 4).all()


def test_kernel_features_are_prefix_causal():
    trades = _trades(180)
    # Cut on a full bar boundary so the comparison uses identical observations.
    cutoff = trades["timestamp"].iloc[len(trades) // 2].floor("min")
    prefix_trades = trades[trades["timestamp"] < cutoff]
    prefix = build_response_kernel_features(
        prefix_trades, kernel_lags=4, estimation_window=40, min_periods=20)
    combined = build_response_kernel_features(
        trades, kernel_lags=4, estimation_window=40, min_periods=20)
    pd.testing.assert_frame_equal(
        prefix, combined.loc[prefix.index, prefix.columns],
        check_freq=False,
    )


def test_h07_walk_forward_pipeline_compares_kernel_to_baselines():
    predictions, report = run_response_kernel_experiment(
        _trades(), n_splits=3, min_train_bars=40,
        kernel_lags=4, estimation_window=50)
    assert report["status"] == "completed"
    assert set(predictions["family"]) == {
        "baseline", "current_flow", "response_kernel"
    }
    assert all("bh_q_value" in row for row in report["results"])


def test_invalid_kernel_parameters_are_rejected():
    trades = _trades(30)
    try:
        build_response_kernel_features(trades, kernel_lags=1)
    except ValueError as exc:
        assert "kernel_lags" in str(exc)
    else:
        raise AssertionError("invalid kernel_lags accepted")

import numpy as np
import pandas as pd
import pytest

from alphaforge.h21_flow_regime import (
    build_flow_regime_features,
    forward_return_target,
    run_flow_regime_suite,
)


def _trades(n_bars=620, seed=211):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-04-01", tz="UTC")
    previous = 1
    for bar in range(n_bars):
        persistence = 0.55 if bar % 150 < 75 else 0.15
        for _ in range(int(rng.poisson(12)) + 2):
            side = previous if rng.random() < persistence else int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.2, 0.55))
            if bar % 97 in range(3):
                size *= 3.0
            price *= np.exp(0.00001 * side * size + rng.normal(0, 0.0001))
            timestamps.append(start + pd.Timedelta(
                seconds=bar * 60 + int(rng.integers(0, 59))
            ))
            prices.append(price)
            sizes.append(size)
            sides.append(side)
            previous = side
    return pd.DataFrame({
        "timestamp": timestamps, "price": prices,
        "size": sizes, "side": sides,
    })


def test_flow_regime_features_have_valid_states_and_finite_ratios():
    bars = build_flow_regime_features(
        _trades(220), state_window=40, min_periods=20
    )
    assert bars["flow_tail_threshold"].notna().sum() > 0
    assert bars["high_volatility_state"].notna().sum() > 0
    assert bars["flow_tail_state"].dropna().isin([0.0, 1.0]).all()
    assert np.isfinite(bars["flow_extremeness"].dropna()).all()


def test_flow_regime_features_are_prefix_causal():
    trades = _trades(240)
    cutoff = trades["timestamp"].iloc[len(trades) // 2].floor("min")
    prefix_trades = trades[trades["timestamp"] < cutoff]
    prefix = build_flow_regime_features(
        prefix_trades, state_window=40, min_periods=20
    )
    combined = build_flow_regime_features(
        trades, state_window=40, min_periods=20
    )
    pd.testing.assert_frame_equal(
        prefix, combined.loc[prefix.index, prefix.columns], check_freq=False
    )


def test_future_price_changes_do_not_rewrite_past_features():
    trades = _trades(220)
    original = build_flow_regime_features(
        trades, state_window=40, min_periods=20
    )
    changed = trades.copy()
    cutoff = changed["timestamp"].sort_values().iloc[len(changed) // 2]
    changed.loc[changed["timestamp"] > cutoff, "price"] *= 1.15
    revised = build_flow_regime_features(
        changed, state_window=40, min_periods=20
    )
    past_index = original.index[original.index < cutoff.floor("min")]
    pd.testing.assert_frame_equal(
        original.loc[past_index], revised.loc[past_index], check_freq=False
    )


def test_h21_h23_suite_runs_matched_walk_forward_ablations():
    predictions, report = run_flow_regime_suite(
        _trades(), n_splits=3, min_train_bars=40,
        state_window=50, min_periods=20,
        n_bootstrap=100, n_permutations=59,
    )
    assert report["status"] == "completed"
    assert report["execution_delay_bars"] == 1
    expected = {
        "baseline", "linear_flow", "H21_tail_conditioned_flow",
        "H22_asymmetric_regime_impact", "H23_lagged_flow_transmission",
    }
    assert set(predictions["family"]) == expected
    assert len(report["results"]) == len(expected)
    assert len(report["paired_comparisons_vs_baseline"]) == len(expected) - 1
    assert len(report["paired_comparisons_vs_linear_flow"]) == len(expected) - 1
    assert {row["challenger"] for row in report["paired_comparisons_vs_linear_flow"]} >= {
        "H21_tail_conditioned_flow", "H22_asymmetric_regime_impact",
        "H23_lagged_flow_transmission",
    }
    assert all("bh_q_value" in row for row in report["results"])


def test_invalid_flow_regime_parameters_are_rejected():
    try:
        build_flow_regime_features(_trades(40), state_window=10)
    except ValueError as exc:
        assert "state_window" in str(exc)
    else:
        raise AssertionError("invalid state_window accepted")



def test_forward_return_target_matches_execution_delay_interval():
    close = pd.Series([100.0, 110.0, 121.0, 133.1])
    target = forward_return_target(close, horizon=1, execution_delay=1)
    assert target.iloc[0] == pytest.approx(np.log(121.0 / 110.0))
    assert target.iloc[1] == pytest.approx(np.log(133.1 / 121.0))
    assert target.iloc[2:].isna().all()


def test_forward_return_target_rejects_invalid_horizon_or_delay():
    close = pd.Series([100.0, 101.0, 102.0])
    with pytest.raises(ValueError, match="horizon"):
        forward_return_target(close, horizon=0)
    with pytest.raises(ValueError, match="execution_delay"):
        forward_return_target(close, execution_delay=-1)


def test_forward_return_target_supports_multi_bar_holding_periods():
    close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
    target = forward_return_target(close, horizon=3, execution_delay=1)
    assert target.iloc[0] == pytest.approx(np.log(104.0 / 101.0))
    assert target.iloc[1] == pytest.approx(np.log(105.0 / 102.0))
    assert target.iloc[2] == pytest.approx(np.log(106.0 / 103.0))
    assert target.iloc[3:].isna().all()

from __future__ import annotations

import numpy as np
import pytest

from alphaforge.selection_bias import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    white_reality_check,
)


def test_probabilistic_sharpe_is_bounded_and_reports_sample_moments():
    rng = np.random.default_rng(12)
    returns = rng.normal(0.001, 0.01, 500)
    result = probabilistic_sharpe_ratio(returns)

    assert 0.0 <= result["probability_sharpe_exceeds_benchmark"] <= 1.0
    assert result["observations"] == 500
    assert result["kurtosis"] > 0
    assert result["sharpe_annualised"] == pytest.approx(
        result["sharpe_per_period"] * np.sqrt(252)
    )


def test_probability_decreases_when_benchmark_increases():
    rng = np.random.default_rng(21)
    returns = rng.normal(0.0008, 0.01, 400)
    low = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0)
    high = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.01)
    assert low["probability_sharpe_exceeds_benchmark"] > high[
        "probability_sharpe_exceeds_benchmark"
    ]


def test_expected_maximum_is_above_mean_for_dispersed_trials():
    sharpes = np.array([-0.02, 0.00, 0.01, 0.03, 0.04])
    result = expected_max_sharpe(sharpes)
    assert result["n_trials"] == len(sharpes)
    assert result["expected_max_sharpe"] > result["mean_trial_sharpe"]


def test_expected_maximum_increases_with_trial_count():
    sharpes = np.array([-0.03, -0.01, 0.00, 0.01, 0.02, 0.03])
    small = expected_max_sharpe(sharpes[:3])
    large = expected_max_sharpe(sharpes)
    assert large["expected_max_sharpe"] > small["expected_max_sharpe"]


def test_deflated_sharpe_is_no_greater_than_unadjusted_probability():
    rng = np.random.default_rng(31)
    returns = rng.normal(0.001, 0.01, 600)
    trials = np.array([-0.01, 0.00, 0.01, 0.02, 0.03, 0.04])
    unadjusted = probabilistic_sharpe_ratio(returns)
    deflated = deflated_sharpe_ratio(returns, trials)
    assert deflated["deflated_sharpe_ratio"] <= (
        unadjusted["probability_sharpe_exceeds_benchmark"] + 1e-12
    )
    assert deflated["n_trials"] == len(trials)


@pytest.mark.parametrize("returns", [[], [0.01, 0.01, 0.01, 0.01]])
def test_invalid_return_samples_are_rejected(returns):
    with pytest.raises(ValueError):
        probabilistic_sharpe_ratio(returns)


def test_expected_maximum_requires_multiple_trials():
    with pytest.raises(ValueError, match="two"):
        expected_max_sharpe([0.1])



def test_sharpe_diagnostics_reject_multidimensional_return_panels():
    with pytest.raises(ValueError, match="one-dimensional"):
        probabilistic_sharpe_ratio(np.ones((20, 2)))
    with pytest.raises(ValueError, match="one-dimensional"):
        deflated_sharpe_ratio(np.ones(20), np.ones((4, 2)))


def test_deflated_sharpe_rejects_flattened_trial_panels():
    with pytest.raises(ValueError, match="one-dimensional"):
        expected_max_sharpe(np.array([[0.01, 0.02], [0.03, 0.04]]))



def test_pbo_runs_all_cscv_partitions_and_is_bounded():
    rng = np.random.default_rng(101)
    returns = rng.normal(0.0002, 0.01, size=(800, 12))
    result = probability_of_backtest_overfitting(returns, n_blocks=8)
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["n_partitions"] == 70
    assert result["n_trials"] == 12
    assert len(result["split_results"]) == 70


def test_pbo_tied_strategies_are_not_counted_as_overfit():
    rng = np.random.default_rng(102)
    one_strategy = rng.normal(0.0003, 0.01, size=800)
    returns = np.column_stack([one_strategy] * 5)
    result = probability_of_backtest_overfitting(returns, n_blocks=8)
    assert result["pbo"] == 0.0
    assert result["median_oos_rank_logit"] == pytest.approx(0.0)


def test_pbo_rejects_invalid_matrix_and_partition_settings():
    with pytest.raises(ValueError, match="two-dimensional"):
        probability_of_backtest_overfitting(np.ones(100))
    with pytest.raises(ValueError, match="even integer"):
        probability_of_backtest_overfitting(np.ones((100, 3)), n_blocks=7)
    with pytest.raises(TypeError, match="even integer"):
        probability_of_backtest_overfitting(np.ones((100, 3)), n_blocks=8.0)
    with pytest.raises(TypeError, match="positive integer"):
        probability_of_backtest_overfitting(
            np.ones((100, 3)), max_combinations=10.0
        )
    with pytest.raises(ValueError, match="non-zero volatility"):
        probability_of_backtest_overfitting(np.ones((100, 3)))
    with pytest.raises(ValueError, match="exceed"):
        probability_of_backtest_overfitting(
            np.random.default_rng(2).normal(size=(100, 3)),
            n_blocks=16, max_combinations=100,
        )



def test_white_reality_check_controls_a_null_strategy_family():
    rng = np.random.default_rng(1)
    benchmark = rng.normal(0.0, 0.01, 500)
    strategies = benchmark[:, None] + rng.normal(0.0, 0.01, (500, 20))
    result = white_reality_check(
        strategies, benchmark, n_bootstrap=499,
        average_block_length=5, random_state=7,
    )
    assert result["n_strategies"] == 20
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["p_value"] > 0.05


def test_white_reality_check_detects_a_strong_best_strategy():
    rng = np.random.default_rng(123)
    benchmark = rng.normal(0.0, 0.01, 500)
    strategies = benchmark[:, None] + rng.normal(0.0, 0.01, (500, 20))
    strategies[:, 0] += 0.002
    result = white_reality_check(
        strategies, benchmark, n_bootstrap=499,
        average_block_length=5, random_state=7,
    )
    assert result["best_strategy_index"] == 0
    assert result["best_mean_excess_return"] > 0
    assert result["p_value"] < 0.05


def test_white_reality_check_rejects_misaligned_or_invalid_inputs():
    with pytest.raises(ValueError, match="time-aligned"):
        white_reality_check(np.ones((30, 2)), np.ones(29))
    with pytest.raises(ValueError, match="finite"):
        white_reality_check(
            np.full((30, 2), np.nan), np.zeros(30)
        )
    with pytest.raises(ValueError, match="at least two"):
        white_reality_check(np.ones((30, 1)), np.zeros(30))
    with pytest.raises(ValueError, match="positive integer"):
        white_reality_check(np.ones((30, 2)), np.zeros(30), n_bootstrap=0)

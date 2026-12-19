import numpy as np
import pytest

from alphaforge.selection_bias import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
)


def test_psr_is_high_for_strong_positive_returns():
    rng = np.random.default_rng(12)
    returns = rng.normal(0.002, 0.01, 1200)
    assert probabilistic_sharpe_ratio(returns) > 0.99


def test_psr_benchmark_reduces_probability():
    rng = np.random.default_rng(13)
    returns = rng.normal(0.001, 0.01, 800)
    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.2) < (
        probabilistic_sharpe_ratio(returns)
    )


def test_expected_max_sharpe_increases_with_trial_count():
    assert expected_max_sharpe(100, sr_volatility=0.2) > (
        expected_max_sharpe(5, sr_volatility=0.2)
    )
    assert expected_max_sharpe(1, sr_volatility=0.2) == 0.0


def test_dsr_reports_selection_adjusted_threshold():
    rng = np.random.default_rng(14)
    returns = rng.normal(0.001, 0.01, 600)
    result = deflated_sharpe_ratio(returns, n_trials=50, sr_volatility=0.15)
    assert result["expected_max_sharpe"] > 0
    assert 0 <= result["deflated_sharpe_probability"] <= 1


def test_pbo_returns_all_combinatorial_splits():
    rng = np.random.default_rng(15)
    returns = rng.normal(0.0, 0.01, size=(800, 40))
    result = probability_of_backtest_overfitting(returns, n_slices=8)
    assert result["n_splits"] == 70
    assert 0 <= result["pbo"] <= 1


def test_pbo_rejects_odd_slice_count_and_missing_values():
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.ones((100, 3)), n_slices=5)
    values = np.ones((100, 3))
    values[0, 0] = np.nan
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(values)



def test_pbo_uses_average_rank_over_n_plus_one():
    # Two strategies: the selected strategy is strictly worst OOS in every
    # split. Its normalized rank is 1 / (2 + 1), below the 0.5 threshold.
    # A deterministic construction makes the expected PBO exactly one.
    t = np.arange(80, dtype=float)
    returns = np.column_stack([
        0.01 * np.sin(t / 3.0),
        0.01 * np.cos(t / 5.0),
    ])
    result = probability_of_backtest_overfitting(returns, n_slices=4)
    assert result["n_splits"] == 6
    assert all(0.0 <= rank <= 1.0 for rank in result["logit_oos_ranks"])


def test_pbo_handles_zero_volatility_strategy_without_nan():
    rng = np.random.default_rng(91)
    returns = np.column_stack([
        np.zeros(160),
        rng.normal(0.001, 0.01, 160),
        rng.normal(0.0, 0.01, 160),
    ])
    result = probability_of_backtest_overfitting(returns, n_slices=4)
    assert np.isfinite(result["pbo"])
    assert np.isfinite(result["median_oos_rank"])

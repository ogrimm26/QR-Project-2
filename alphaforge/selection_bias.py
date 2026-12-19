"""Selection-aware Sharpe inference.

The Deflated Sharpe Ratio is a probabilistic Sharpe test against an estimated
expected-maximum benchmark across a declared set of trials. It does not repair
leakage, omitted trials, invalid returns or misspecified execution costs.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew


_EULER_MASCHERONI = 0.5772156649015329


def _clean_returns(returns) -> np.ndarray:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    values = values[np.isfinite(values)]
    if len(values) < 4:
        raise ValueError("at least four finite return observations are required")
    if np.std(values, ddof=1) <= 0:
        raise ValueError("returns must have positive sample volatility")
    return values


def probabilistic_sharpe_ratio(
    returns,
    *,
    benchmark_sharpe: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float | int]:
    """Estimate P(Sharpe > benchmark) using sample skewness and kurtosis.

    This standard PSR approximation assumes independent, identically
    distributed periodic returns. Sharpe values are per-period, matching the
    input frequency; annualised values are supplied for reporting only.
    Overlapping labels, serial correlation and volatility clustering require
    separate treatment and can make this probability overconfident.
    """
    values = _clean_returns(returns)
    if not np.isfinite(benchmark_sharpe):
        raise ValueError("benchmark_sharpe must be finite")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")

    observed = float(np.mean(values) / np.std(values, ddof=1))
    sample_skew = float(skew(values, bias=False))
    sample_kurtosis = float(kurtosis(values, fisher=False, bias=False))
    variance_term = (
        1.0 - sample_skew * observed
        + ((sample_kurtosis - 1.0) / 4.0) * observed**2
    )
    if not np.isfinite(variance_term) or variance_term <= 0:
        raise ValueError("Sharpe sampling variance is not positive and finite")

    z_score = (
        (observed - benchmark_sharpe) * math.sqrt(len(values) - 1)
        / math.sqrt(variance_term)
    )
    probability = float(norm.cdf(z_score))
    annualisation = math.sqrt(periods_per_year)
    return {
        "observations": len(values),
        "sharpe_per_period": observed,
        "benchmark_sharpe_per_period": float(benchmark_sharpe),
        "sharpe_annualised": observed * annualisation,
        "benchmark_sharpe_annualised": float(benchmark_sharpe) * annualisation,
        "skewness": sample_skew,
        "kurtosis": sample_kurtosis,
        "sampling_variance_term": variance_term,
        "z_score": float(z_score),
        "probability_sharpe_exceeds_benchmark": probability,
    }


def expected_max_sharpe(trial_sharpes) -> dict[str, float | int]:
    """Estimate the expected maximum of a Gaussian trial-Sharpe population.

    Trial Sharpes must be per-period estimates from comparable return
    frequencies and evaluation lengths. This approximation is not suitable
    when the trial distribution is strongly non-Gaussian or highly dependent.
    """
    values = np.asarray(trial_sharpes, dtype=float)
    if values.ndim != 1:
        raise ValueError("trial_sharpes must be one-dimensional")
    values = values[np.isfinite(values)]
    n_trials = len(values)
    if n_trials < 2:
        raise ValueError("at least two finite trial Sharpes are required")
    dispersion = float(np.std(values, ddof=1))
    centre = float(np.mean(values))
    if dispersion <= 0:
        return {
            "n_trials": n_trials,
            "mean_trial_sharpe": centre,
            "trial_sharpe_dispersion": 0.0,
            "expected_max_sharpe": centre,
        }

    quantile_1 = norm.ppf(1.0 - 1.0 / n_trials)
    quantile_2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    extreme_value_adjustment = (
        (1.0 - _EULER_MASCHERONI) * quantile_1
        + _EULER_MASCHERONI * quantile_2
    )
    benchmark = centre + dispersion * extreme_value_adjustment
    return {
        "n_trials": int(n_trials),
        "mean_trial_sharpe": centre,
        "trial_sharpe_dispersion": dispersion,
        "expected_max_sharpe": float(benchmark),
    }


def deflated_sharpe_ratio(
    returns,
    trial_sharpes,
    *,
    periods_per_year: int = 252,
) -> dict[str, float | int]:
    """Calculate DSR against the expected maximum across all declared trials.

    The trial list must include every attempted comparable strategy variant,
    not only successful or retained candidates. Use per-period Sharpes on the
    same frequency and comparable evaluation windows.
    """
    benchmark = expected_max_sharpe(trial_sharpes)
    inference = probabilistic_sharpe_ratio(
        returns,
        benchmark_sharpe=float(benchmark["expected_max_sharpe"]),
        periods_per_year=periods_per_year,
    )
    return {
        **inference,
        "n_trials": benchmark["n_trials"],
        "mean_trial_sharpe": benchmark["mean_trial_sharpe"],
        "trial_sharpe_dispersion": benchmark["trial_sharpe_dispersion"],
        "expected_max_sharpe": benchmark["expected_max_sharpe"],
        "deflated_sharpe_ratio": inference[
            "probability_sharpe_exceeds_benchmark"
        ],
    }



def probability_of_backtest_overfitting(
    returns_matrix,
    *,
    n_blocks: int = 8,
    metric: str = "sharpe",
    higher_is_better: bool = True,
    max_combinations: int = 10_000,
) -> dict:
    """Estimate PBO with combinatorially symmetric cross-validation.

    Input is a finite matrix shaped (time observations, strategy variants).
    Chronological observations are divided into contiguous blocks. For each
    half-block IS/OOS partition, the best IS strategy is selected and its
    relative rank among all strategies is measured on the complementary OOS
    blocks. PBO is the fraction of splits where that OOS rank is below median.

    This is a selection-bias diagnostic, not a chronological deployment test.
    """
    values = np.asarray(returns_matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("returns_matrix must be two-dimensional")
    n_observations, n_trials = values.shape
    if n_trials < 2:
        raise ValueError("at least two strategy variants are required")
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool):
        raise ValueError("n_blocks must be an even integer of at least four")
    if n_blocks < 4 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer of at least four")
    if n_observations < n_blocks:
        raise ValueError("observations must be at least n_blocks")
    if not np.isfinite(values).all():
        raise ValueError("returns_matrix must contain only finite values")
    if metric not in {"sharpe", "mean"}:
        raise ValueError("metric must be 'sharpe' or 'mean'")
    if not isinstance(max_combinations, int) or isinstance(max_combinations, bool):
        raise ValueError("max_combinations must be a positive integer")
    if max_combinations < 1:
        raise ValueError("max_combinations must be positive")

    partitions = list(combinations(range(n_blocks), n_blocks // 2))
    if len(partitions) > max_combinations:
        raise ValueError(
            f"{len(partitions)} CSCV partitions exceed max_combinations="
            f"{max_combinations}; reduce n_blocks"
        )
    blocks = np.array_split(np.arange(n_observations), n_blocks)

    def score(sample: np.ndarray) -> np.ndarray:
        means = np.mean(sample, axis=0)
        if metric == "mean":
            return means
        standard_deviations = np.std(sample, axis=0, ddof=1)
        return np.divide(
            means, standard_deviations,
            out=np.full(n_trials, np.nan),
            where=standard_deviations > 0,
        )

    split_results = []
    for in_sample_blocks in partitions:
        out_sample_blocks = tuple(
            block for block in range(n_blocks) if block not in in_sample_blocks
        )
        in_sample_index = np.concatenate([blocks[index] for index in in_sample_blocks])
        out_sample_index = np.concatenate([blocks[index] for index in out_sample_blocks])
        in_sample_scores = score(values[in_sample_index])
        out_sample_scores = score(values[out_sample_index])
        if not np.isfinite(in_sample_scores).all() or not np.isfinite(out_sample_scores).all():
            raise ValueError("each strategy must have non-zero volatility in every split")
        selection_scores = in_sample_scores if higher_is_better else -in_sample_scores
        selected_strategy = int(np.argmax(selection_scores))
        oriented_oos = out_sample_scores if higher_is_better else -out_sample_scores
        ranks = rankdata(oriented_oos, method="average")
        relative_rank = float(ranks[selected_strategy] / (n_trials + 1))
        logit = float(math.log(relative_rank / (1.0 - relative_rank)))
        split_results.append({
            "selected_strategy": selected_strategy,
            "oos_relative_rank": relative_rank,
            "oos_rank_logit": logit,
            "in_sample_score": float(in_sample_scores[selected_strategy]),
            "out_sample_score": float(out_sample_scores[selected_strategy]),
        })

    logits = np.asarray([item["oos_rank_logit"] for item in split_results])
    return {
        "pbo": float(np.mean(logits < 0.0)),
        "n_trials": int(n_trials),
        "n_observations": int(n_observations),
        "n_blocks": int(n_blocks),
        "n_partitions": len(split_results),
        "metric": metric,
        "higher_is_better": higher_is_better,
        "median_oos_rank_logit": float(np.median(logits)),
        "mean_oos_rank_logit": float(np.mean(logits)),
        "split_results": split_results,
    }



def white_reality_check(
    strategy_returns,
    benchmark_returns,
    *,
    n_bootstrap: int = 999,
    average_block_length: float = 10.0,
    random_state: int = 19,
) -> dict:
    """White's Reality Check for the best strategy's mean excess return.

    Returns are aligned by time. The null is that no submitted strategy has
    positive expected excess return over the benchmark. A circular stationary
    bootstrap preserves short-range dependence; all strategy differentials are
    recentered under the joint null before resampling.
    """
    strategies = np.asarray(strategy_returns, dtype=float)
    benchmark = np.asarray(benchmark_returns, dtype=float)
    if strategies.ndim != 2:
        raise ValueError("strategy_returns must be two-dimensional")
    if benchmark.ndim != 1:
        raise ValueError("benchmark_returns must be one-dimensional")
    if strategies.shape[0] != len(benchmark) or strategies.shape[1] < 2:
        raise ValueError(
            "at least two strategy variants must be time-aligned with the benchmark"
        )
    if len(benchmark) < 20:
        raise ValueError("at least 20 aligned return observations are required")
    if not np.isfinite(strategies).all() or not np.isfinite(benchmark).all():
        raise ValueError("strategy and benchmark returns must be finite")
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if not np.isfinite(average_block_length) or average_block_length < 1:
        raise ValueError("average_block_length must be finite and at least one")

    differentials = strategies - benchmark[:, None]
    observed_means = np.mean(differentials, axis=0)
    best_index = int(np.argmax(observed_means))
    sample_size = len(benchmark)
    observed_statistic = float(
        math.sqrt(sample_size) * max(float(observed_means[best_index]), 0.0)
    )
    null_differentials = differentials - observed_means[None, :]
    rng = np.random.default_rng(random_state)
    restart_probability = 1.0 / average_block_length
    bootstrap_statistics = np.empty(n_bootstrap, dtype=float)

    for bootstrap_index in range(n_bootstrap):
        indices = np.empty(sample_size, dtype=int)
        current = int(rng.integers(sample_size))
        for time_index in range(sample_size):
            if time_index == 0 or rng.random() < restart_probability:
                current = int(rng.integers(sample_size))
            else:
                current = (current + 1) % sample_size
            indices[time_index] = current
        bootstrap_means = np.mean(null_differentials[indices], axis=0)
        bootstrap_statistics[bootstrap_index] = (
            math.sqrt(sample_size) * max(float(np.max(bootstrap_means)), 0.0)
        )

    p_value = float(
        (1 + np.count_nonzero(bootstrap_statistics >= observed_statistic))
        / (n_bootstrap + 1)
    )
    return {
        "observations": int(sample_size),
        "n_strategies": int(strategies.shape[1]),
        "best_strategy_index": best_index,
        "best_mean_excess_return": float(observed_means[best_index]),
        "reality_check_statistic": observed_statistic,
        "p_value": p_value,
        "n_bootstrap": n_bootstrap,
        "average_block_length": float(average_block_length),
        "bootstrap_standard_deviation": float(np.std(bootstrap_statistics, ddof=1))
        if n_bootstrap > 1 else 0.0,
    }

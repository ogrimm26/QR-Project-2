"""Selection-bias diagnostics for strategy research.

Implements Probabilistic/Deflated Sharpe Ratios and a CSCV-style PBO
diagnostic. Inputs are periodic strategy returns, not annualised Sharpe
ratios. These diagnostics complement, rather than replace, walk-forward OOS.
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm, skew, kurtosis

_EULER_MASCHERONI = 0.5772156649015329


def _finite_returns(returns) -> np.ndarray:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    values = values[np.isfinite(values)]
    if len(values) < 3:
        raise ValueError("at least three finite return observations are required")
    if np.std(values, ddof=1) == 0:
        raise ValueError("returns must have non-zero sample volatility")
    return values


def probabilistic_sharpe_ratio(returns, *, benchmark_sharpe: float = 0.0) -> float:
    """Probability that true per-period Sharpe exceeds a benchmark."""
    values = _finite_returns(returns)
    if not np.isfinite(benchmark_sharpe):
        raise ValueError("benchmark_sharpe must be finite")
    n = len(values)
    sr = float(np.mean(values) / np.std(values, ddof=1))
    sample_skew = float(skew(values, bias=False))
    sample_kurtosis = float(kurtosis(values, fisher=False, bias=False))
    variance_term = (
        1.0 - sample_skew * sr
        + ((sample_kurtosis - 1.0) / 4.0) * sr**2
    )
    if not np.isfinite(variance_term) or variance_term <= 0:
        return float("nan")
    z_score = (sr - benchmark_sharpe) * math.sqrt(n - 1) / math.sqrt(variance_term)
    return float(ndtr(z_score))


def expected_max_sharpe(n_trials: int, *, sr_volatility: float) -> float:
    """Approximate expected maximum Sharpe across independent trials."""
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if not np.isfinite(sr_volatility) or sr_volatility < 0:
        raise ValueError("sr_volatility must be finite and non-negative")
    if n_trials == 1 or sr_volatility == 0:
        return 0.0
    first = norm.ppf(1.0 - 1.0 / n_trials)
    second = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_volatility * (
        (1.0 - _EULER_MASCHERONI) * first
        + _EULER_MASCHERONI * second
    ))


def deflated_sharpe_ratio(
    returns, *, n_trials: int, sr_volatility: float
) -> dict[str, float | int]:
    """Return DSR probability and its selection-adjusted Sharpe threshold."""
    values = _finite_returns(returns)
    threshold = expected_max_sharpe(n_trials, sr_volatility=sr_volatility)
    probability = probabilistic_sharpe_ratio(values, benchmark_sharpe=threshold)
    return {
        "deflated_sharpe_probability": probability,
        "observed_sharpe": float(np.mean(values) / np.std(values, ddof=1)),
        "expected_max_sharpe": threshold,
        "n_trials": n_trials,
        "observations": len(values),
    }


def probability_of_backtest_overfitting(
    returns, *, n_slices: int = 8, max_combinations: int = 10_000
) -> dict[str, float | int | list[float]]:
    """Estimate PBO via CSCV on a time-by-strategy return matrix.

    Contiguous slices are assigned to in-sample and complementary OOS sets.
    For each split, select the in-sample Sharpe winner and measure its OOS
    relative rank. PBO is the fraction of splits where that rank is below
    the OOS median. This is a selection diagnostic, not a chronological
    deployment simulation or a replacement for a final holdout.
    """
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("returns must be a two-dimensional time-by-strategy matrix")
    if not isinstance(n_slices, int) or n_slices < 4 or n_slices % 2:
        raise ValueError("n_slices must be an even integer of at least four")
    if matrix.shape[0] < n_slices or matrix.shape[1] < 2:
        raise ValueError("need at least n_slices observations and two strategies")
    if not np.isfinite(matrix).all():
        raise ValueError("returns matrix must be finite; handle missing data explicitly")
    if not isinstance(max_combinations, int) or max_combinations < 1:
        raise ValueError("max_combinations must be a positive integer")

    blocks = [part for part in np.array_split(np.arange(len(matrix)), n_slices)]
    splits = list(combinations(range(n_slices), n_slices // 2))
    if len(splits) > max_combinations:
        raise ValueError(
            f"{len(splits)} CSCV splits exceed max_combinations={max_combinations}"
        )

    def sharpes(sample):
        volatility = sample.std(axis=0, ddof=1)
        return np.divide(
            sample.mean(axis=0), volatility,
            out=np.full(volatility.shape, -np.inf), where=volatility > 0,
        )

    logits, selected_ranks = [], []
    for in_slices in splits:
        in_idx = np.concatenate([blocks[i] for i in in_slices])
        out_slices = tuple(i for i in range(n_slices) if i not in in_slices)
        out_idx = np.concatenate([blocks[i] for i in out_slices])
        in_scores, out_scores = sharpes(matrix[in_idx]), sharpes(matrix[out_idx])
        winner = int(np.argmax(in_scores))
        # Average ascending rank (1 = worst, N = best), normalized by
        # N + 1 as in the standard CSCV/PBO construction. Midranks handle
        # ties; zero-volatility strategies receive -inf and tie together.
        less = int(np.sum(out_scores < out_scores[winner]))
        equal = int(np.sum(out_scores == out_scores[winner]))
        average_rank = less + (equal + 1) / 2.0
        omega = float(average_rank / (len(out_scores) + 1))
        logits.append(math.log(omega / (1.0 - omega)))
        selected_ranks.append(rank)

    return {
        "pbo": float(np.mean(np.asarray(logits) <= 0.0)),
        "median_oos_rank": float(np.median(selected_ranks)),
        "n_slices": n_slices,
        "n_strategies": int(matrix.shape[1]),
        "n_splits": len(splits),
        "logit_oos_ranks": logits,
    }

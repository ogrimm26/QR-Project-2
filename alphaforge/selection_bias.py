"""Selection-aware Sharpe inference.

The Deflated Sharpe Ratio is a probabilistic Sharpe test against an estimated
expected-maximum benchmark across a declared set of trials. It does not repair
leakage, omitted trials, invalid returns or misspecified execution costs.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew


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

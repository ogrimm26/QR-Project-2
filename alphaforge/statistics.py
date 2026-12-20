"""Dependence-aware uncertainty estimates for time-series research."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _block_sample(values: np.ndarray, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Sample contiguous non-circular blocks until the original length is reached."""
    n = len(values)
    starts = rng.integers(0, n - block_length + 1, size=int(np.ceil(n / block_length)))
    sample = np.concatenate([values[start:start + block_length] for start in starts])
    return sample[:n]


def block_bootstrap_ci(
    values,
    *,
    statistic: str = "mean",
    block_length: int = 10,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 19,
) -> dict[str, float | int | str]:
    """Moving-block bootstrap CI for a mean or annualisation-free Sharpe estimate."""
    data = np.asarray(values, dtype=float)
    if data.ndim != 1:
        raise ValueError("values must be one-dimensional")
    data = data[np.isfinite(data)]
    if len(data) < 10:
        raise ValueError("values must contain at least 10 finite observations")
    if not 1 <= block_length <= len(data):
        raise ValueError("block_length must be between 1 and sample length")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if statistic not in {"mean", "sharpe"}:
        raise ValueError("statistic must be 'mean' or 'sharpe'")

    def calculate(sample: np.ndarray) -> float:
        if statistic == "mean":
            return float(np.mean(sample))
        deviation = np.std(sample, ddof=1)
        return float(np.mean(sample) / deviation) if deviation > 0 else float("nan")

    estimate = calculate(data)
    rng = np.random.default_rng(random_state)
    draws = np.asarray([
        calculate(_block_sample(data, block_length, rng))
        for _ in range(n_bootstrap)
    ])
    draws = draws[np.isfinite(draws)]
    if len(draws) < n_bootstrap * 0.9:
        raise ValueError("too many degenerate bootstrap samples")
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail])
    return {
        "statistic": statistic,
        "estimate": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "confidence": confidence,
        "block_length": block_length,
        "n_bootstrap": n_bootstrap,
        "observations": len(data),
    }


def block_bootstrap_ic_ci(
    prediction,
    target,
    *,
    block_length: int = 10,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 19,
) -> dict[str, float | int]:
    """Paired moving-block bootstrap CI for Spearman information coefficient."""
    x = np.asarray(prediction, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("prediction and target must be aligned one-dimensional arrays")
    valid = np.isfinite(x) & np.isfinite(y)
    pairs = np.column_stack([x, y])
    if int(valid.sum()) < 10:
        raise ValueError("at least 10 finite aligned pairs are required")
    if not 1 <= block_length <= len(pairs):
        raise ValueError("block_length must be between 1 and sample length")
    if n_bootstrap < 100 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap count or confidence level")

    valid_pairs = pairs[np.isfinite(pairs).all(axis=1)]
    if np.ptp(valid_pairs[:, 0]) == 0 or np.ptp(valid_pairs[:, 1]) == 0:
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan"),
                "confidence": confidence, "block_length": block_length,
                "n_bootstrap": n_bootstrap, "observations": int(valid.sum()),
                "time_axis_observations": len(pairs)}
    estimate = float(spearmanr(valid_pairs[:, 0], valid_pairs[:, 1]).statistic)
    if not np.isfinite(estimate):
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan"),
                "confidence": confidence, "block_length": block_length,
                "n_bootstrap": n_bootstrap, "observations": int(valid.sum())}
    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(n_bootstrap):
        sample = _block_sample(pairs, block_length, rng)
        sample = sample[np.isfinite(sample).all(axis=1)]
        if len(sample) < 10:
            continue
        if np.ptp(sample[:, 0]) == 0 or np.ptp(sample[:, 1]) == 0:
            continue
        value = spearmanr(sample[:, 0], sample[:, 1]).statistic
        if np.isfinite(value):
            draws.append(float(value))
    if len(draws) < n_bootstrap * 0.9:
        raise ValueError("too many degenerate bootstrap samples")
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail])
    return {
        "estimate": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "confidence": confidence,
        "block_length": block_length,
        "n_bootstrap": n_bootstrap,
        "observations": int(valid.sum()),
        "time_axis_observations": len(pairs),
    }




def block_bootstrap_ic_sensitivity(
    prediction,
    target,
    *,
    block_lengths,
    horizon: int = 1,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 19,
) -> list[dict[str, float | int | bool]]:
    """Evaluate IC intervals across defensible moving-block lengths.

    The caller supplies the sensitivity grid. Every block must be at least as
    long as the forward-label horizon, since shorter blocks cannot preserve
    even the mechanical overlap induced by that horizon. This is a lower
    bound, not a claim that a block of length H captures all dependence.
    Missing pairs remain on the original timestamp axis during resampling.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    lengths = list(block_lengths)
    if not lengths:
        raise ValueError("block_lengths cannot be empty")
    if any(
        not isinstance(length, (int, np.integer))
        or isinstance(length, bool)
        or length < horizon
        for length in lengths
    ):
        raise ValueError("each block length must be an integer >= horizon")
    if len(set(lengths)) != len(lengths):
        raise ValueError("block_lengths must be unique")

    results = []
    for index, length in enumerate(lengths):
        result = block_bootstrap_ic_ci(
            prediction,
            target,
            block_length=int(length),
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            random_state=random_state + index,
        )
        results.append({
            **result,
            "horizon": int(horizon),
            "ci_excludes_zero": bool(
                result["lower"] > 0.0 or result["upper"] < 0.0
            ),
            "interval_width": float(result["upper"] - result["lower"]),
        })
    return results


def paired_block_bootstrap_ic_difference(
    challenger_prediction, baseline_prediction, target, *,
    block_length: int = 10, n_bootstrap: int = 1000,
    confidence: float = 0.95, random_state: int = 19,
) -> dict[str, float | int]:
    """Paired block-bootstrap interval for challenger IC minus baseline IC."""
    challenger = np.asarray(challenger_prediction, dtype=float)
    baseline = np.asarray(baseline_prediction, dtype=float)
    actual = np.asarray(target, dtype=float)
    if (challenger.ndim != 1 or baseline.ndim != 1 or actual.ndim != 1
            or not (len(challenger) == len(baseline) == len(actual))):
        raise ValueError("all inputs must be aligned one-dimensional arrays")
    if len(actual) < 10 or not 1 <= block_length <= len(actual):
        raise ValueError("invalid sample or block length")
    if n_bootstrap < 100 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap count or confidence")
    sample_matrix = np.column_stack([challenger, baseline, actual])
    valid = np.isfinite(sample_matrix).all(axis=1)
    if valid.sum() < 10:
        raise ValueError("at least 10 complete aligned observations are required")

    def delta(sample):
        sample = sample[np.isfinite(sample).all(axis=1)]
        if len(sample) < 10:
            return np.nan
        if any(np.ptp(sample[:, index]) == 0 for index in range(3)):
            return np.nan
        return float(
            spearmanr(sample[:, 0], sample[:, 2]).statistic
            - spearmanr(sample[:, 1], sample[:, 2]).statistic
        )

    estimate = delta(sample_matrix)
    if not np.isfinite(estimate):
        raise ValueError("paired IC difference is undefined for the supplied predictions")
    rng = np.random.default_rng(random_state)
    draws = [
        value for _ in range(n_bootstrap)
        if np.isfinite(value := delta(_block_sample(sample_matrix, block_length, rng)))
    ]
    if len(draws) < n_bootstrap * 0.9:
        raise ValueError("too many degenerate bootstrap samples")
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail])
    centered_draws = np.asarray(draws, dtype=float) - estimate
    p_value = float(
        (1 + np.sum(np.abs(centered_draws) >= abs(estimate))) / (len(draws) + 1)
    )
    return {
        "estimate": estimate, "lower": float(lower), "upper": float(upper),
        "p_value": p_value,
        "confidence": confidence, "block_length": block_length,
        "n_bootstrap": n_bootstrap, "observations": int(valid.sum()),
    }

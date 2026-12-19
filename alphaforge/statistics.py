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
    pairs = np.column_stack([x[valid], y[valid]])
    if len(pairs) < 10:
        raise ValueError("at least 10 finite aligned pairs are required")
    if not 1 <= block_length <= len(pairs):
        raise ValueError("block_length must be between 1 and sample length")
    if n_bootstrap < 100 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap count or confidence level")

    estimate = float(spearmanr(pairs[:, 0], pairs[:, 1]).statistic)
    if not np.isfinite(estimate):
        return {"estimate": float("nan"), "lower": float("nan"), "upper": float("nan"),
                "confidence": confidence, "block_length": block_length,
                "n_bootstrap": n_bootstrap, "observations": len(pairs)}
    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(n_bootstrap):
        sample = _block_sample(pairs, block_length, rng)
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
        "observations": len(pairs),
    }

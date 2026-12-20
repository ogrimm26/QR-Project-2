"""Time-series falsification tests and family-wise discovery controls."""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr

def circular_shift_test(prediction, target, n_permutations: int = 499,
                        min_shift: int = 10, random_state: int = 19) -> dict:
    """Two-sided circular-shift diagnostic on the original time axis.

    Missing observations remain at their timestamps. Each null draw rotates
    the target (including its missingness mask) relative to the fixed
    prediction series, then computes Spearman correlation on finite pairs.
    The test assumes approximate stationarity and is not a universal p-value.
    """
    x = np.asarray(prediction, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("prediction and target must be aligned one-dimensional arrays")
    if n_permutations < 1 or min_shift < 1:
        raise ValueError("n_permutations and min_shift must be positive")
    n = len(x)
    valid = np.isfinite(x) & np.isfinite(y)
    observations = int(valid.sum())
    if n < max(20, 2 * min_shift + 2) or observations < 10:
        return {"ic": np.nan, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": observations,
                "time_axis_observations": n}
    observed = float(spearmanr(x[valid], y[valid]).statistic)
    if not np.isfinite(observed):
        return {"ic": np.nan, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": observations,
                "time_axis_observations": n}
    shifts = np.arange(min_shift, n - min_shift + 1)
    if len(shifts) == 0:
        return {"ic": observed, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": observations,
                "time_axis_observations": n}
    rng = np.random.default_rng(random_state)
    null = []
    for shift in rng.choice(shifts, size=n_permutations, replace=True):
        shifted = np.roll(y, int(shift))
        paired = np.isfinite(x) & np.isfinite(shifted)
        if paired.sum() < 10 or np.ptp(x[paired]) == 0 or np.ptp(shifted[paired]) == 0:
            continue
        value = spearmanr(x[paired], shifted[paired]).statistic
        if np.isfinite(value):
            null.append(float(value))
    if not null:
        p_value = np.nan
    else:
        p_value = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))
    return {"ic": observed, "p_value": float(p_value),
            "null_mean": float(np.mean(null)) if null else np.nan,
            "n_permutations": len(null), "observations": observations,
            "time_axis_observations": n}

def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    result = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    values = p[valid]
    if not len(values):
        return result
    if ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    result[valid] = restored
    return result

def benjamini_yekutieli(p_values) -> np.ndarray:
    """Benjamini-Yekutieli adjusted p-values under arbitrary test dependence.

    The BY procedure multiplies BH adjusted p-values by the harmonic factor
    H_m = sum(1 / i, i=1..m), where m is the number of finite p-values. It
    controls the false-discovery rate under arbitrary dependence, assuming
    the individual p-values are themselves valid. Missing values are
    preserved, matching benjamini_hochberg.
    """
    p = np.asarray(p_values, dtype=float)
    adjusted = benjamini_hochberg(p)
    valid_count = int(np.isfinite(p).sum())
    if valid_count == 0:
        return adjusted
    dependence_factor = float(np.sum(1.0 / np.arange(1, valid_count + 1)))
    adjusted[np.isfinite(adjusted)] = np.minimum(
        adjusted[np.isfinite(adjusted)] * dependence_factor,
        1.0,
    )
    return adjusted

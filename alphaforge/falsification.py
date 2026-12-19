"""Time-series falsification tests and family-wise discovery controls."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def circular_shift_test(prediction, target, n_permutations: int = 499,
                        min_shift: int = 10, random_state: int = 19) -> dict:
    """Two-sided circular-shift null preserving each series' serial structure.

    The test asks whether the observed alignment is stronger than alignments
    obtained by shifting the target series. It assumes approximate stationarity
    over the evaluated segment and is a diagnostic, not a universal p-value.
    """
    frame = pd.DataFrame({"prediction": prediction, "target": target}).dropna()
    x = frame["prediction"].to_numpy()
    y = frame["target"].to_numpy()
    n = len(frame)
    if n < max(20, 2 * min_shift + 2):
        return {"ic": np.nan, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": n}
    observed = float(spearmanr(x, y).statistic)
    if not np.isfinite(observed):
        return {"ic": np.nan, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": n}
    rng = np.random.default_rng(random_state)
    shifts = np.arange(min_shift, n - min_shift + 1)
    if len(shifts) == 0:
        return {"ic": observed, "p_value": np.nan, "null_mean": np.nan,
                "n_permutations": 0, "observations": n}
    null = []
    for shift in rng.choice(shifts, size=n_permutations, replace=True):
        value = spearmanr(x, np.roll(y, int(shift))).statistic
        if np.isfinite(value):
            null.append(float(value))
    p_value = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))
    return {"ic": observed, "p_value": float(p_value),
            "null_mean": float(np.mean(null)) if null else np.nan,
            "n_permutations": len(null), "observations": n}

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

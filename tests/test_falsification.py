import numpy as np
import pandas as pd
import pytest
from alphaforge.falsification import benjamini_hochberg, circular_shift_test

def test_bh_adjustment_is_monotone_in_sorted_pvalues():
    p = np.array([.04, .01, .03, .5])
    q = benjamini_hochberg(p)
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-12)
    assert np.all(q >= p)

def test_bh_preserves_missing_values():
    q = benjamini_hochberg([.01, np.nan, .2])
    assert np.isnan(q[1])
    assert q[0] == pytest.approx(.02)

def test_circular_shift_finds_strong_alignment():
    rng = np.random.default_rng(8)
    x = pd.Series(rng.normal(size=300))
    y = x + rng.normal(scale=.1, size=300)
    result = circular_shift_test(x, y, n_permutations=99, min_shift=20)
    assert result["ic"] > .9
    assert result["p_value"] <= .05

def test_circular_shift_returns_nan_for_short_series():
    result = circular_shift_test(pd.Series(range(10)), pd.Series(range(10)))
    assert np.isnan(result["p_value"])



def test_circular_shift_preserves_missing_timestamp_positions():
    rng = np.random.default_rng(81)
    x = rng.normal(size=300)
    y = x + rng.normal(scale=0.2, size=300)
    x[90:110] = np.nan
    y[200:215] = np.nan

    result = circular_shift_test(
        x, y, n_permutations=199, min_shift=20, random_state=12
    )

    assert result["time_axis_observations"] == 300
    assert result["observations"] == 265
    assert result["n_permutations"] > 0
    assert result["ic"] > 0.9


def test_circular_shift_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="aligned"):
        circular_shift_test(np.ones(20), np.ones(19))

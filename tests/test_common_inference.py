import numpy as np
import pandas as pd
import pytest

from alphaforge.evaluation import paired_oos_comparisons, summarize_oos_predictions
from alphaforge.statistics import (
    block_bootstrap_ic_ci,
    paired_block_bootstrap_ic_difference,
    block_bootstrap_ic_sensitivity,
)


def test_block_bootstrap_keeps_missing_observations_in_time_axis():
    rng = np.random.default_rng(42)
    target = rng.normal(size=300)
    prediction = target + rng.normal(scale=0.4, size=300)
    prediction[100:115] = np.nan
    result = block_bootstrap_ic_ci(
        prediction, target, block_length=8, n_bootstrap=150, random_state=7
    )
    assert result["observations"] == 285
    assert result["estimate"] > 0.8
    assert result["lower"] <= result["estimate"] <= result["upper"]


def test_paired_block_bootstrap_compares_incremental_ic():
    rng = np.random.default_rng(8)
    target = rng.normal(size=400)
    baseline = target + rng.normal(scale=1.0, size=400)
    challenger = target + rng.normal(scale=0.25, size=400)
    result = paired_block_bootstrap_ic_difference(
        challenger, baseline, target,
        block_length=10, n_bootstrap=200, random_state=9,
    )
    assert result["estimate"] > 0
    assert result["lower"] > 0


def test_paired_block_bootstrap_requires_aligned_series():
    with pytest.raises(ValueError, match="aligned"):
        paired_block_bootstrap_ic_difference(np.ones(20), np.ones(19), np.ones(20))


def test_common_oos_summary_reports_fold_stability_and_uncertainty():
    rng = np.random.default_rng(5)
    target = rng.normal(size=240)
    prediction = target + rng.normal(scale=0.5, size=240)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=240, freq="min"),
        "fold": np.repeat([1, 2, 3], 80),
        "family": "challenger",
        "prediction": prediction,
        "target": target,
    })
    result = summarize_oos_predictions(
        frame, horizon=1, n_bootstrap=120, n_permutations=120,
    )[0]
    assert result["observations"] == 240
    assert result["fold_count"] == 3
    assert result["positive_fold_fraction"] == 1.0
    assert result["ic_ci_lower"] <= result["spearman_ic"] <= result["ic_ci_upper"]
    assert 0 <= result["bh_q_value"] <= 1


def test_common_oos_summary_rejects_missing_contract_columns():
    with pytest.raises(ValueError, match="missing columns"):
        summarize_oos_predictions(pd.DataFrame({"prediction": [1], "target": [1]}))



def test_paired_comparison_keeps_timestamps_missing_from_challenger():
    rng = np.random.default_rng(22)
    target = rng.normal(size=300)
    baseline = target + rng.normal(size=300)
    challenger = target + rng.normal(scale=0.4, size=300)
    rows = []
    for index in range(300):
        rows.append({"timestamp": index, "family": "baseline",
                     "prediction": baseline[index], "target": target[index]})
        if not 100 <= index < 120:
            rows.append({"timestamp": index, "family": "challenger",
                         "prediction": challenger[index], "target": target[index]})
    result = paired_oos_comparisons(
        pd.DataFrame(rows), baseline="baseline", horizon=1,
        n_bootstrap=120, random_state=4,
    )[0]
    assert result["observations"] == 280
    assert result["delta_ic_ci_lower"] <= result["delta_spearman_ic"]
    assert result["delta_spearman_ic"] > 0



def test_ic_bootstrap_sensitivity_preserves_gaps_and_reports_each_block_length():
    rng = np.random.default_rng(314)
    target = rng.normal(size=360)
    prediction = target + rng.normal(scale=0.5, size=360)
    prediction[70:82] = np.nan
    target[210:220] = np.nan

    results = block_bootstrap_ic_sensitivity(
        prediction,
        target,
        block_lengths=[5, 10, 20],
        horizon=5,
        n_bootstrap=150,
        random_state=17,
    )

    assert [item["block_length"] for item in results] == [5, 10, 20]
    assert {item["observations"] for item in results} == {338}
    assert all(item["horizon"] == 5 for item in results)
    assert all(item["lower"] <= item["estimate"] <= item["upper"] for item in results)
    assert all(item["interval_width"] >= 0 for item in results)
    assert all(isinstance(item["ci_excludes_zero"], bool) for item in results)


def test_ic_bootstrap_sensitivity_rejects_blocks_shorter_than_label_horizon():
    with pytest.raises(ValueError, match=">= horizon"):
        block_bootstrap_ic_sensitivity(
            np.arange(50), np.arange(50), block_lengths=[2, 5], horizon=3
        )


def test_ic_bootstrap_sensitivity_requires_unique_nonempty_grid():
    with pytest.raises(ValueError, match="unique"):
        block_bootstrap_ic_sensitivity(
            np.arange(50), np.arange(50), block_lengths=[5, 5], horizon=1
        )
    with pytest.raises(ValueError, match="cannot be empty"):
        block_bootstrap_ic_sensitivity(
            np.arange(50), np.arange(50), block_lengths=[], horizon=1
        )

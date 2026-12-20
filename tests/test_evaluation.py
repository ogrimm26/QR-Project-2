import numpy as np
import pandas as pd
import pytest
from alphaforge.evaluation import (
    information_coefficient, purged_walk_forward_splits,
    strategy_metrics, summarize_oos_predictions,
)

def test_walk_forward_has_no_future_training():
    folds = list(purged_walk_forward_splits(120, n_splits=4, test_size=20, embargo=3))
    assert len(folds) == 4
    for train, test in folds:
        assert train.max() < test.min()
        assert len(np.intersect1d(train, test)) == 0

def test_embargo_removes_recent_training_observations():
    train, test = next(purged_walk_forward_splits(100, n_splits=2, test_size=20, embargo=5))
    assert test.min() - train.max() == 6

def test_ic_detects_monotonic_relation():
    x = pd.Series(np.arange(20))
    assert information_coefficient(x, x ** 2) == pytest.approx(1.0)

def test_strategy_costs_reduce_pnl():
    idx = pd.RangeIndex(20)
    signal = pd.Series(np.ones(20), index=idx)
    ret = pd.Series(np.full(20, .001), index=idx)
    gross = strategy_metrics(signal, ret, cost_bps=0)
    costly = strategy_metrics(signal, ret, cost_bps=10)
    assert costly["net_return"] < gross["net_return"]



def test_oos_summary_rejects_time_axis_shorter_than_label_horizon():
    predictions = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=10, freq="min"),
        "prediction": np.linspace(-1, 1, 10),
        "target": np.linspace(-0.5, 0.5, 10),
        "family": ["flow"] * 10,
    })

    with pytest.raises(ValueError, match="at least horizon observations"):
        summarize_oos_predictions(
            predictions, horizon=11, n_bootstrap=100, n_permutations=100
        )




def test_multi_horizon_report_separates_horizons_and_adjusts_one_family():
    from alphaforge.evaluation import summarize_multi_horizon_predictions

    rng = np.random.default_rng(42)
    n = 100
    rows = []
    for horizon, strength in ((1, 0.8), (5, 0.2), (15, -0.1)):
        target = rng.normal(size=n)
        prediction = strength * target + rng.normal(scale=0.5, size=n)
        for i, (pred, actual) in enumerate(zip(prediction, target)):
            rows.append({
                "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=i),
                "horizon_bars": horizon,
                "family": "signal",
                "prediction": pred,
                "target": actual,
            })
    report = summarize_multi_horizon_predictions(
        pd.DataFrame(rows), n_bootstrap=100, n_permutations=30,
    )
    assert {row["horizon_bars"] for row in report} == {1, 5, 15}
    assert len(report) == 3
    assert all("bh_q_value" in row for row in report)
    assert all(row["observations"] == n for row in report)
    from alphaforge.falsification import benjamini_hochberg
    expected_q = benjamini_hochberg([row["shift_test_p"] for row in report])
    assert [row["bh_q_value"] for row in report] == pytest.approx(expected_q)


def test_multi_horizon_report_rejects_duplicate_identity_and_invalid_horizons():
    from alphaforge.evaluation import summarize_multi_horizon_predictions

    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=30, freq="min"),
        "horizon_bars": 1,
        "family": "signal",
        "prediction": np.arange(30, dtype=float),
        "target": np.arange(30, dtype=float),
    })
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        summarize_multi_horizon_predictions(duplicate)
    frame.loc[0, "horizon_bars"] = 0
    with pytest.raises(ValueError, match="positive integers"):
        summarize_multi_horizon_predictions(frame)



def test_paired_multi_horizon_comparisons_match_baseline_by_model():
    from alphaforge.evaluation import paired_multi_horizon_comparisons

    rng = np.random.default_rng(123)
    n = 80
    rows = []
    for horizon in (1, 5):
        target = rng.normal(size=n)
        for model in ("ridge", "tree"):
            for family in ("momentum", "signal"):
                noise_scale = 1.0 if family == "momentum" else 0.25
                prediction = target + rng.normal(scale=noise_scale, size=n)
                for i, (pred, actual) in enumerate(zip(prediction, target)):
                    rows.append({
                        "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=i),
                        "horizon_bars": horizon,
                        "model": model,
                        "family": family,
                        "prediction": pred,
                        "target": actual,
                    })
    result = paired_multi_horizon_comparisons(
        pd.DataFrame(rows), baseline="momentum", n_bootstrap=100,
    )
    assert len(result) == 4
    assert {row["horizon_bars"] for row in result} == {1, 5}
    assert {row["model"] for row in result} == {"ridge", "tree"}
    assert all(row["baseline"] == "momentum" for row in result)
    assert all(row["observations"] == n for row in result)


def test_research_suite_evaluator_adjusts_across_experiments_without_mixing_units():
    from alphaforge.evaluation import summarize_research_suite_predictions
    from alphaforge.falsification import benjamini_hochberg

    rng = np.random.default_rng(2026)
    rows = []
    for unit in ("event_bars", "clock_bars"):
        for experiment in ("H01", "H03"):
            target = rng.normal(size=120)
            for family, scale in (("baseline", 1.0), ("challenger", 0.25)):
                prediction = target + rng.normal(scale=scale, size=120)
                for i, (pred, actual) in enumerate(zip(prediction, target)):
                    rows.append({
                        "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=i),
                        "experiment": experiment,
                        "sampling_unit": unit,
                        "horizon_bars": 1,
                        "family": family,
                        "prediction": pred,
                        "target": actual,
                    })
    summaries, paired = summarize_research_suite_predictions(
        pd.DataFrame(rows), n_bootstrap=100, n_permutations=30,
    )
    assert len(summaries) == 8
    assert len(paired) == 4
    assert {row["sampling_unit"] for row in summaries} == {
        "event_bars", "clock_bars"
    }
    for unit in ("event_bars", "clock_bars"):
        selected = [row for row in summaries if row["sampling_unit"] == unit]
        expected = benjamini_hochberg([row["shift_test_p"] for row in selected])
        assert [row["bh_q_value"] for row in selected] == pytest.approx(expected)
    assert {row["experiment"] for row in paired} == {"H01", "H03"}
    assert all(row["observations"] == 120 for row in paired)


def test_research_suite_rejects_duplicate_identity_and_missing_sampling_unit():
    from alphaforge.evaluation import summarize_research_suite_predictions

    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=40, freq="min"),
        "experiment": "H01",
        "sampling_unit": "event_bars",
        "horizon_bars": 1,
        "family": "baseline",
        "prediction": np.arange(40, dtype=float),
        "target": np.arange(40, dtype=float),
    })
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        summarize_research_suite_predictions(duplicate)
    frame.loc[0, "sampling_unit"] = None
    with pytest.raises(ValueError, match="labels"):
        summarize_research_suite_predictions(frame)


def test_research_suite_paired_comparisons_preserve_model_strata():
    from alphaforge.evaluation import summarize_research_suite_predictions

    rng = np.random.default_rng(91)
    rows = []
    for model in ("ridge", "tree"):
        target = rng.normal(size=120)
        for family, scale in (("baseline", 1.0), ("challenger", 0.2)):
            prediction = target + rng.normal(scale=scale, size=120)
            for i, (pred, actual) in enumerate(zip(prediction, target)):
                rows.append({
                    "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=i),
                    "experiment": "H03",
                    "sampling_unit": "clock_bars",
                    "horizon_bars": 1,
                    "family": family,
                    "model": model,
                    "prediction": pred,
                    "target": actual,
                })
    summaries, paired = summarize_research_suite_predictions(
        pd.DataFrame(rows), group_columns=("family", "model"),
        n_bootstrap=100, n_permutations=30,
    )
    assert len(summaries) == 4
    assert len(paired) == 2
    assert {row["model"] for row in paired} == {"ridge", "tree"}
    assert all(row["observations"] == 120 for row in paired)


def test_paired_oos_comparison_reports_centered_block_bootstrap_p_value():
    from alphaforge.evaluation import paired_oos_comparisons

    rng = np.random.default_rng(71)
    target = rng.normal(size=160)
    baseline = target * 0.1 + rng.normal(scale=1.0, size=160)
    challenger = target * 0.8 + rng.normal(scale=0.5, size=160)
    rows = []
    for family, prediction in (
        ("trade_flow", baseline),
        ("depth", challenger),
    ):
        rows.extend(
            {
                "family": family,
                "timestamp": i,
                "prediction": float(prediction[i]),
                "target": float(target[i]),
            }
            for i in range(len(target))
        )

    result = paired_oos_comparisons(
        pd.DataFrame(rows),
        baseline="trade_flow",
        horizon=5,
        n_bootstrap=100,
    )

    assert len(result) == 1
    assert 0.0 <= result[0]["p_value"] <= 1.0
    assert result[0]["delta_spearman_ic"] > 0

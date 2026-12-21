import numpy as np
import pandas as pd
import pytest

from alphaforge.h11_symbolic_discovery import (
    _expression_library,
    run_symbolic_discovery,
)


def _bars(n=650, seed=22):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.012, n)
    volume = rng.lognormal(8, 0.4, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, 0.002, n)),
        "high": close * (1 + np.abs(rng.normal(0, 0.006, n))),
        "low": close * (1 - np.abs(rng.normal(0, 0.006, n))),
        "close": close, "volume": volume,
    })


def _planted_volume_alpha_bars(n=850, seed=31):
    """Synthetic data with a known, strictly lagged volume-surprise signal."""
    rng = np.random.default_rng(seed)
    volume = np.exp(rng.normal(8.0, 0.6, n))
    log_volume = np.log1p(volume)
    volume_surprise = (
        pd.Series(log_volume)
        - pd.Series(log_volume).rolling(20, min_periods=20).mean()
    ).fillna(0.0).to_numpy()

    returns = rng.normal(0.0, 0.001, n)
    returns[1:] = (
        0.007 * volume_surprise[:-1]
        + rng.normal(0.0, 0.001, n - 1)
    )
    close = 100.0 * np.exp(np.cumsum(returns))
    open_price = close * np.exp(rng.normal(0.0, 0.0005, n))
    high = np.maximum(open_price, close) * np.exp(
        rng.uniform(0.0005, 0.004, n)
    )
    low = np.minimum(open_price, close) * np.exp(
        -rng.uniform(0.0005, 0.004, n)
    )
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def test_symbolic_grammar_is_finite_and_causal():
    bars = _bars()
    from alphaforge.features import daily_features

    features = daily_features(bars)
    library = _expression_library(features)
    assert 10 <= len(library) <= 30

    prefix = _expression_library(features.iloc[:400])
    full = _expression_library(features)
    for name in prefix:
        pd.testing.assert_series_equal(
            prefix[name][0], full[name][0].iloc[:400],
            check_names=False,
        )


def test_symbolic_discovery_selects_on_train_and_returns_oos_predictions():
    predictions, report = run_symbolic_discovery(
        _bars(), horizon=3, n_splits=3, min_train=80
    )

    assert report["status"] == "completed"
    assert len(predictions) > 0
    assert predictions["expression"].notna().all()
    assert set(predictions["fold"]) == {1, 2, 3}
    assert report["grammar_size"] >= 10
    assert set(predictions["family"]) == {"baseline", "symbolic"}
    assert report["paired_comparisons_vs_baseline"]
    assert all(
        "inner_oos_mean_abs_ic" in item
        for item in report["selected_expressions"]
    )
    assert all(
        item["inner_fold_count"] >= 1
        for item in report["selected_expressions"]
    )
    budget = report["search_budget"]
    assert report["grammar_version"] == "h11_finite_ohlcv_v1"
    assert len(report["grammar_sha256"]) == 64
    assert budget["grammar_sha256"] == report["grammar_sha256"]
    assert budget["grammar_size"] == report["grammar_size"]
    assert budget["grammar_size"] == len(report["grammar_manifest"])
    assert budget["candidate_proposals"] == (
        budget["grammar_size"] * budget["outer_folds_attempted"]
    )
    assert budget["candidate_fold_attempts"] == sum(
        row["candidate_fold_attempts"] for row in report["candidate_audit"]
    )
    assert budget["candidate_fold_attempts"] == sum(
        row["candidate_count"] * row["inner_fold_count"]
        for row in report["candidate_audit"]
    )
    assert budget["valid_candidate_fold_scores"] == sum(
        candidate["inner_fold_count"]
        for row in report["candidate_audit"]
        for candidate in row["candidate_scores"]
    )
    assert all(
        row["scored_candidate_count"] + row["rejected_candidate_count"]
        == report["grammar_size"]
        for row in report["candidate_audit"]
    )
    assert len({
        item["expression"] for item in report["grammar_manifest"]
    }) == report["grammar_size"]
    for audit, selection in zip(
        report["candidate_audit"], report["selected_expressions"]
    ):
        scored_names = [item["expression"] for item in audit["candidate_scores"]]
        rejected_names = [
            item["expression"] for item in audit["rejected_candidates"]
        ]
        assert len(scored_names) == len(set(scored_names))
        assert len(rejected_names) == len(set(rejected_names))
        assert set(scored_names).isdisjoint(rejected_names)
        assert audit["candidate_scores"] == sorted(
            audit["candidate_scores"],
            key=lambda item: (-item["score"], item["expression"]),
        )
        assert audit["candidate_scores"][0]["expression"] == selection["expression"]
    # This generator has no predictive relationship between past features
    # and future returns. Discovery should not turn selection into evidence.
    assert abs(report["oos_spearman_ic"]) < 0.30


def test_symbolic_discovery_recovers_a_planted_lagged_alpha():
    predictions, report = run_symbolic_discovery(
        _planted_volume_alpha_bars(),
        horizon=1,
        n_splits=3,
        min_train=100,
    )

    assert report["status"] == "completed"
    assert report["oos_observations"] > 100
    assert report["oos_spearman_ic"] > 0.50
    assert any(
        "volume_surprise" in item["expression"]
        for item in report["selected_expressions"]
    )
    assert predictions["target"].notna().all()


def test_future_data_perturbation_cannot_change_first_oos_fold():
    bars = _bars()
    horizon = 1
    n_splits = 3
    test_size = max(20, len(bars) // (n_splits + 2))
    first_test = len(bars) - n_splits * test_size
    first_test_stop = first_test + test_size
    first_perturbation = first_test_stop + horizon

    altered = bars.copy()
    future_index = altered.index[first_perturbation:]
    scale = np.linspace(1.1, 1.8, len(future_index))
    price_columns = ["open", "high", "low", "close"]
    altered.loc[future_index, price_columns] = (
        altered.loc[future_index, price_columns].multiply(scale, axis=0)
    )
    altered.loc[future_index, "volume"] *= 10.0

    original_predictions, original_report = run_symbolic_discovery(
        bars, horizon=horizon, n_splits=n_splits, min_train=80
    )
    altered_predictions, altered_report = run_symbolic_discovery(
        altered, horizon=horizon, n_splits=n_splits, min_train=80
    )
    repeated_predictions, repeated_report = run_symbolic_discovery(
        bars, horizon=horizon, n_splits=n_splits, min_train=80
    )
    pd.testing.assert_frame_equal(original_predictions, repeated_predictions)
    assert (
        original_report["selected_expressions"]
        == repeated_report["selected_expressions"]
    )
    assert original_report["candidate_audit"] == repeated_report["candidate_audit"]
    assert original_report["search_budget"] == repeated_report["search_budget"]

    columns = ["timestamp", "family", "expression", "prediction", "target"]
    original_first_fold = (
        original_predictions.loc[original_predictions["fold"] == 1, columns]
        .sort_values(["timestamp", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    altered_first_fold = (
        altered_predictions.loc[altered_predictions["fold"] == 1, columns]
        .sort_values(["timestamp", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(original_first_fold, altered_first_fold)
    assert (
        original_report["selected_expressions"][0]
        == altered_report["selected_expressions"][0]
    )


def test_symbolic_discovery_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="invalid"):
        run_symbolic_discovery(_bars(200), min_train=10)

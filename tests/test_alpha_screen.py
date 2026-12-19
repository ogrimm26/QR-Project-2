import numpy as np
import pandas as pd
import pytest

from alphaforge.alpha_screen import screen_oos_candidates


def _inputs(n=60):
    timestamps = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    prices = pd.DataFrame({
        "timestamp": timestamps,
        "close": 100.0 * np.exp(np.arange(n) * 0.002),
        "volume": np.full(n, 100_000.0),
    })
    predictions = pd.concat([
        pd.DataFrame({
            "timestamp": timestamps,
            "family": "baseline",
            "prediction": -1.0,
        }),
        pd.DataFrame({
            "timestamp": timestamps,
            "family": "candidate",
            "prediction": 1.0,
        }),
    ], ignore_index=True)
    return predictions, prices


def test_economic_screen_finds_candidate_that_beats_baseline_after_costs():
    predictions, prices = _inputs()
    results, summary = screen_oos_candidates(predictions, prices)

    candidate = results[results.family == "candidate"]
    assert len(candidate) == 3
    assert candidate.net_return.gt(0).all()
    assert candidate.net_return_vs_baseline.gt(0).all()
    assert candidate.screen_pass.all()
    assert summary["screen_pass_families"] == ["candidate"]
    assert len(summary["cost_scenario_parameters"]) == 3
    assert candidate.per_bar_sharpe.notna().all()


def test_economic_screen_requires_identical_oos_timestamps():
    predictions, prices = _inputs()
    predictions = predictions.drop(
        predictions[(predictions.family == "candidate")].index[-1]
    )
    with pytest.raises(ValueError, match="identical timestamps"):
        screen_oos_candidates(predictions, prices)


def test_economic_screen_rejects_duplicate_family_timestamps():
    predictions, prices = _inputs()
    predictions = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique prediction timestamps"):
        screen_oos_candidates(predictions, prices)


def test_economic_screen_requires_baseline_and_unique_scenario_names():
    predictions, prices = _inputs()
    with pytest.raises(ValueError, match="baseline family"):
        screen_oos_candidates(predictions, prices, baseline="missing")
    with pytest.raises(ValueError, match="unique"):
        screen_oos_candidates(
            predictions,
            prices,
            cost_scenarios=({"name": "same"}, {"name": "same"}),
        )


def test_economic_screen_rejects_empty_or_invalid_inputs():
    predictions, prices = _inputs()
    with pytest.raises(ValueError, match="must not be empty"):
        screen_oos_candidates(predictions.iloc[0:0], prices)
    with pytest.raises(ValueError, match="capital positive"):
        screen_oos_candidates(predictions, prices, capital=0)



def test_economic_screen_rejects_nonfinite_predictions():
    predictions, prices = _inputs()
    predictions.loc[0, "prediction"] = np.nan
    with pytest.raises(ValueError, match="finite numeric"):
        screen_oos_candidates(predictions, prices)



def test_economic_screen_passes_horizon_matched_holding_period():
    predictions, prices = _inputs()
    results, summary = screen_oos_candidates(
        predictions, prices, holding_period_bars=3
    )
    assert summary["holding_period_bars"] == 3
    assert results["holding_period_bars"].eq(3).all()

import numpy as np
import pandas as pd
import pytest

from alphaforge.macro_experiment import (
    _paired_mae_test,
    run_macro_financial_experiment,
)


def _synthetic_panel(n=320):
    rng = np.random.default_rng(42)
    macro = rng.normal(size=n).cumsum()
    returns = 0.0002 * macro + rng.normal(scale=0.01, size=n)
    close = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame({
        "decision_date": pd.date_range("2010-01-01", periods=n, freq="B", tz="UTC"),
        "close": close,
        "target_forward_log_return": np.roll(returns, -1),
        "DGS10__level": 2.0 + 0.1 * macro,
        "DGS10__change": np.r_[np.nan, np.diff(macro)],
        "DGS10_DGS2_spread": 0.5 + 0.05 * macro,
        "FEDFUNDS__change": np.r_[np.nan, np.diff(macro)] * 0.01,
        "CPIAUCSL__yoy_pct_change": 0.02 * macro,
        "BAA10Y_AAA10Y_spread": 0.8 + 0.03 * macro,
    }).iloc[:-1].reset_index(drop=True)


def test_macro_experiment_returns_matched_walk_forward_predictions():
    predictions, report = run_macro_financial_experiment(
        _synthetic_panel(), n_splits=3, min_train=60,
        n_bootstrap=100, n_permutations=79, random_state=7,
    )
    assert report["status"] == "completed"
    assert report["folds"] == 3
    assert set(predictions["family"]) == {"market_only", "macro_augmented"}
    counts = predictions.groupby("family")["timestamp"].nunique()
    assert counts.nunique() == 1
    assert report["paired_comparisons"][0]["challenger"] == "macro_augmented"
    assert set(predictions["volatility_regime"]) == {"high_volatility", "low_volatility"}
    assert {"policy_regime", "inflation_regime", "credit_regime"}.issubset(predictions)
    assert predictions["policy_regime"].nunique() == 2
    assert predictions["inflation_regime"].nunique() == 2
    assert predictions["credit_regime"].nunique() == 2
    assert report["regime_results"]
    assert {item["regime_axis"] for item in report["regime_results"]} == {
        "volatility", "policy", "inflation", "credit"
    }
    assert report["regime_thresholds"]
    assert all("threshold" in fold["policy"]
               for fold in report["regime_thresholds"].values())
    assert all("threshold" in fold["volatility"]
               for fold in report["regime_thresholds"].values())
    assert report["conditional_loss_tests"]
    assert {item["regime_axis"] for item in report["conditional_loss_tests"]} == {
        "volatility", "policy", "inflation", "credit"
    }
    assert all(item["observations"] >= 0
               for item in report["conditional_loss_tests"])


def test_macro_experiment_rejects_missing_macro_features():
    panel = _synthetic_panel().drop(columns=[
        "DGS10__level", "DGS10__change", "DGS10_DGS2_spread",
        "FEDFUNDS__change", "CPIAUCSL__yoy_pct_change",
        "BAA10Y_AAA10Y_spread",
    ])
    with pytest.raises(ValueError, match="no usable"):
        run_macro_financial_experiment(panel, min_train=60)


def test_macro_experiment_reports_insufficient_data():
    panel = _synthetic_panel(50)
    predictions, report = run_macro_financial_experiment(
        panel, n_splits=3, min_train=60
    )
    assert predictions.empty
    assert report["status"] == "insufficient_data"



def test_paired_mae_hac_detects_known_macro_error_improvement():
    target = np.sin(np.arange(80) / 4.0)
    rows = []
    for index, value in enumerate(target):
        rows.extend([
            {"timestamp": index, "family": "market_only",
             "prediction": 0.0, "target": value},
            {"timestamp": index, "family": "macro_augmented",
             "prediction": value * 0.8, "target": value},
        ])
    result = _paired_mae_test(pd.DataFrame(rows), horizon=5)
    assert result["observations"] == 80
    assert result["mae_improvement"] > 0
    assert np.isfinite(result["hac_t"])
    assert np.isfinite(result["p_value"])
    assert result["hac_lags"] == 5

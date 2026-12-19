import numpy as np
import pandas as pd
import pytest

from alphaforge.macro_experiment import run_macro_financial_experiment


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
    assert set(predictions["regime"]) == {"high_volatility", "low_volatility"}
    assert report["regime_results"]
    assert all(item["regime"] in {"high_volatility", "low_volatility"}
               for item in report["regime_results"])


def test_macro_experiment_rejects_missing_macro_features():
    panel = _synthetic_panel().drop(columns=[
        "DGS10__level", "DGS10__change", "DGS10_DGS2_spread"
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

import numpy as np
import pandas as pd
from alphaforge.h14_forecast_disagreement import run_forecast_disagreement_experiment


def _bars(n=650):
    rng = np.random.default_rng(14)
    ret = rng.normal(0, .012, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, .002, n)),
        "high": close * (1 + np.abs(rng.normal(0, .005, n))),
        "low": close * (1 - np.abs(rng.normal(0, .005, n))),
        "close": close, "volume": rng.lognormal(8, .5, n),
    })


def test_h14_returns_oos_disagreement_and_confidence_weight():
    predictions, report = run_forecast_disagreement_experiment(
        _bars(), horizon=3, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert {"disagreement", "confidence_weight", "weighted_prediction"} <= set(predictions)
    assert predictions.confidence_weight.between(0, 1).all()
    assert report["calibration_by_fold"]
    assert report["paired_comparisons_vs_ensemble_mean"]
    assert {row["family"] for row in report["results"]} == {"ensemble_mean", "confidence_weighted"}

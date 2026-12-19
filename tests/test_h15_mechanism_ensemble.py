import numpy as np
import pandas as pd
from alphaforge.h15_mechanism_ensemble import run_mechanism_ensemble_experiment


def _bars(n=650):
    rng = np.random.default_rng(15)
    ret = rng.normal(0, .012, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, .002, n)),
        "high": close * (1 + np.abs(rng.normal(0, .005, n))),
        "low": close * (1 - np.abs(rng.normal(0, .005, n))),
        "close": close, "volume": rng.lognormal(8, .5, n),
    })


def test_h15_mechanism_ensemble_is_oos_and_reports_components():
    predictions, report = run_mechanism_ensemble_experiment(
        _bars(), horizon=3, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert {"pred_trend", "pred_range_risk", "pred_liquidity",
            "ensemble_prediction"} <= set(predictions)
    assert "equal_weight_ensemble" in {row["family"] for row in report["results"]}
    assert report["paired_comparisons_vs_trend"]

import numpy as np
import pandas as pd
from alphaforge.h06_liquidity_volatility import run_liquidity_volatility_experiment


def _bars(n=650):
    rng = np.random.default_rng(31)
    ret = rng.normal(0, .01, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, .002, n)),
        "high": close * (1 + np.abs(rng.normal(0, .005, n))),
        "low": close * (1 - np.abs(rng.normal(0, .005, n))),
        "close": close, "volume": rng.lognormal(8, .5, n),
    })


def test_h06_walk_forward_comparison():
    predictions, report = run_liquidity_volatility_experiment(
        _bars(), horizon=3, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert set(predictions.family) == {"baseline", "liquidity_volatility"}
    assert predictions.prediction.notna().all()
    assert report["paired_comparisons_vs_baseline"]
    assert all(np.isnan(row["directional_accuracy"]) for row in report["results"])


def test_h06_one_day_horizon_has_a_non_degenerate_target():
    predictions, report = run_liquidity_volatility_experiment(
        _bars(), horizon=1, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert predictions.target.abs().sum() > 0

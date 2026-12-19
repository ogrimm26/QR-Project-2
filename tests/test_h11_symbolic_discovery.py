import numpy as np
import pandas as pd

from alphaforge.h11_symbolic_discovery import (
    _expression_library, run_symbolic_discovery,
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
            check_names=False)


def test_symbolic_discovery_selects_on_train_and_returns_oos_predictions():
    predictions, report = run_symbolic_discovery(
        _bars(), horizon=3, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert len(predictions) > 0
    assert predictions["expression"].notna().all()
    assert set(predictions["fold"]) == {1, 2, 3}
    assert report["grammar_size"] >= 10
    assert set(predictions["family"]) == {"baseline", "symbolic"}
    assert report["paired_comparisons_vs_baseline"]
    assert all("inner_oos_mean_abs_ic" in item for item in report["selected_expressions"])
    assert all(item["inner_fold_count"] >= 1 for item in report["selected_expressions"])


def test_symbolic_discovery_rejects_invalid_parameters():
    try:
        run_symbolic_discovery(_bars(200), min_train=10)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid minimum training size accepted")

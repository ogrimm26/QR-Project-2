import numpy as np
import pandas as pd
from alphaforge.h12_microstructure_transfer import run_microstructure_transfer_experiment


def _bars(seed, n=600):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, .01, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, .002, n)),
        "high": close * (1 + np.abs(rng.normal(0, .005, n))),
        "low": close * (1 - np.abs(rng.normal(0, .005, n))),
        "close": close, "volume": rng.lognormal(8, .5, n),
    })


def test_h12_transfer_compares_target_and_pooled_sources():
    predictions, report = run_microstructure_transfer_experiment(
        {"A": _bars(1), "B": _bars(2)}, "A",
        horizon=3, n_splits=3, min_train=80)
    assert report["status"] == "completed"
    assert set(predictions.family) == {"target_only", "pooled_transfer", "nearest_transfer"}
    assert report["paired_comparisons_vs_target_only"]
    assert report["donor_selection_by_fold"]



def test_h12_source_training_labels_end_before_target_test_start():
    _, report = run_microstructure_transfer_experiment(
        {"A": _bars(10), "B": _bars(20)}, "A",
        horizon=5, n_splits=3, min_train=80,
    )
    assert report["status"] == "completed"
    for cutoff in report["source_training_cutoffs"]:
        assert cutoff["max_source_label_end"] < cutoff["test_start"]

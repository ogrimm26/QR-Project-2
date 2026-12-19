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

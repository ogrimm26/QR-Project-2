import numpy as np
import pandas as pd
import pytest
from alphaforge.experiments import run_entropy_experiment

def test_h02_runs_fold_isolated_models_and_reports_null_adjustment():
    rng = np.random.default_rng(22)
    bars = 800
    stamps = []
    prices = []
    sizes = []
    sides = []
    price = 100.0
    for i in range(bars):
        base = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(seconds=10 * i)
        latent = 1 if (i // 25) % 2 == 0 else -1
        for j in range(3):
            side = latent if rng.random() < .65 else -latent
            price *= np.exp(.00002 * side + rng.normal(0, .0001))
            stamps.append(base + pd.Timedelta(milliseconds=100 * j))
            prices.append(price)
            sizes.append(float(rng.uniform(.1, 1.0)))
            sides.append(side)
    trades = pd.DataFrame({"timestamp": stamps, "price": prices,
                           "size": sizes, "side": sides})
    predictions, report = run_entropy_experiment(
        trades, bar_seconds=10, horizon=1, n_splits=4, min_train_bars=50)
    assert report["status"] == "completed"
    assert report["target"] == "log(close[t+2]/close[t+1])"
    assert report["execution_delay_bars"] == 1
    assert report["fold_embargo_bars"] == 1
    assert "paired_comparisons_vs_flow" in report
    assert report["random_seeds"]["block_bootstrap"] == 19
    assert not predictions.empty
    assert {
        "spearman_ic", "shift_test_p", "bh_q_value", "ic_ci_lower",
        "ic_ci_upper", "ic_block_length", "time_axis_observations",
        "ic_time_axis_observations",
    }.issubset(report["results"][0])
    assert report["results"][0]["time_axis_observations"] >= report["results"][0]["observations"]
    assert predictions["fold"].min() >= 1
    assert predictions["target"].isna().any()
    assert predictions.groupby(["family", "model"])["timestamp"].nunique().eq(
        predictions.groupby(["family", "model"])["timestamp"].nunique().iloc[0]
    ).all()


def test_h02_trade_bars_reject_nonfinite_prices_and_invalid_timestamps():
    from alphaforge.experiments import aggregate_trade_bars

    trades = pd.DataFrame({"timestamp": ["2025-01-01T00:00:00Z"], "price": [np.nan], "size": [1.0], "side": [1]})
    with pytest.raises(ValueError, match="finite numeric"):
        aggregate_trade_bars(trades)
    trades["price"] = 100.0
    trades["timestamp"] = "not-a-time"
    with pytest.raises(ValueError, match="timestamp"):
        aggregate_trade_bars(trades)



def test_h02_rejects_negative_execution_delay():
    rng = np.random.default_rng(4)
    timestamps = pd.date_range("2026-01-01", periods=80, freq="s", tz="UTC")
    trades = pd.DataFrame({
        "timestamp": timestamps,
        "price": 100.0 * np.exp(np.arange(80) * 0.0001),
        "size": np.ones(80),
        "side": np.where(np.arange(80) % 2 == 0, 1, -1),
    })
    with pytest.raises(ValueError, match="execution_delay"):
        run_entropy_experiment(trades, execution_delay=-1)

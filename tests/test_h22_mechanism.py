import numpy as np
import pandas as pd
import pytest

from alphaforge.h22_mechanism import run_h22_mechanism_ablation


def _trades(n_bars=620, seed=441):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-04-01", tz="UTC")
    previous = 1
    for bar in range(n_bars):
        persistence = 0.55 if bar % 150 < 75 else 0.15
        for _ in range(int(rng.poisson(12)) + 2):
            side = previous if rng.random() < persistence else int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.2, 0.55))
            if bar % 97 in range(3):
                size *= 3.0
            price *= np.exp(0.00001 * side * size + rng.normal(0, 0.0001))
            timestamps.append(start + pd.Timedelta(
                seconds=bar * 60 + int(rng.integers(0, 59))
            ))
            prices.append(price)
            sizes.append(size)
            sides.append(side)
            previous = side
    return pd.DataFrame({
        "timestamp": timestamps, "price": prices,
        "size": sizes, "side": sides,
    })


def test_h22_mechanism_ablation_uses_matched_oos_samples():
    predictions, report = run_h22_mechanism_ablation(
        _trades(),
        horizon=5,
        n_splits=3,
        min_train_bars=40,
        state_window=50,
        min_periods=20,
        n_bootstrap=100,
        n_permutations=59,
    )
    expected = {
        "baseline",
        "linear_flow",
        "H22_symmetric_buy_sell",
        "H22_volatility_interactions",
        "H22_tail_interactions",
        "H22_full",
    }
    assert report["status"] == "completed"
    assert set(predictions["family"]) == expected
    assert set(report["families"]) == expected
    timestamp_sets = [
        set(group.timestamp)
        for _, group in predictions.groupby("family")
    ]
    assert all(timestamps == timestamp_sets[0] for timestamps in timestamp_sets)
    assert len(report["results"]) == len(expected)
    assert len(report["paired_comparisons_vs_baseline"]) == len(expected) - 1
    assert len(report["paired_comparisons_vs_linear_flow"]) == len(expected) - 1


def test_h22_mechanism_reports_fold_coefficients_and_sign_stability():
    _, report = run_h22_mechanism_ablation(
        _trades(),
        horizon=5,
        n_splits=3,
        min_train_bars=40,
        state_window=50,
        min_periods=20,
        n_bootstrap=100,
        n_permutations=59,
    )
    assert report["fold_coefficients"]
    assert report["coefficient_stability"]
    assert all(
        np.isfinite(row["standardized_coefficient"])
        for row in report["fold_coefficients"]
    )
    assert all(row["fold_count"] == 3 for row in report["coefficient_stability"])


def test_h22_mechanism_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="horizon"):
        run_h22_mechanism_ablation(_trades(100), horizon=0)
    with pytest.raises(ValueError, match="execution_delay"):
        run_h22_mechanism_ablation(_trades(100), execution_delay=-1)

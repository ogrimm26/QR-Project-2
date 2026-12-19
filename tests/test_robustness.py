import numpy as np
import pandas as pd
import pytest

from alphaforge.robustness import regime_stability_report


def test_regime_report_includes_overall_and_conditional_rows():
    rng = np.random.default_rng(21)
    n = 120
    target = rng.normal(size=n)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "family": "flow",
        "regime": np.where(np.arange(n) < 60, "calm", "stress"),
        "prediction": target + rng.normal(scale=0.2, size=n),
        "target": target,
        "net_return_bps": target * 2 - 0.1,
    })
    result = regime_stability_report(frame, min_observations=20)
    assert len(result) == 3
    overall = next(row for row in result if row["regime"] == "__all__")
    assert overall["observations"] == 120
    assert overall["spearman_ic"] > 0.9
    assert overall["net_return_observations"] == 120


def test_small_regime_is_retained_but_not_scored():
    n = 30
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "regime": ["calm"] * 25 + ["stress"] * 5,
        "prediction": np.arange(n),
        "target": np.arange(n) + 0.1,
    })
    result = regime_stability_report(
        frame, group_columns=(), min_observations=20, net_return_column=None
    )
    stress = next(row for row in result if row["regime"] == "stress")
    assert stress["status"] == "insufficient_sample"
    assert stress["observations"] == 5
    assert np.isnan(stress["spearman_ic"])


def test_regime_report_rejects_missing_columns_and_invalid_threshold():
    with pytest.raises(ValueError):
        regime_stability_report(pd.DataFrame({"prediction": [1]}))
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=10, freq="min"),
        "regime": "calm",
        "prediction": np.arange(10),
        "target": np.arange(10),
    })
    with pytest.raises(ValueError):
        regime_stability_report(frame, group_columns=(), min_observations=5)


def test_regime_report_is_invariant_to_input_row_order():
    rng = np.random.default_rng(22)
    n = 100
    target = rng.normal(size=n)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "family": "baseline",
        "regime": np.where(np.arange(n) % 2, "risk_on", "risk_off"),
        "prediction": target + rng.normal(scale=0.3, size=n),
        "target": target,
    })
    first = regime_stability_report(frame, net_return_column=None)
    second = regime_stability_report(
        frame.sample(frac=1, random_state=7), net_return_column=None
    )
    for a, b in zip(first, second):
        assert a["regime"] == b["regime"]
        assert a["spearman_ic"] == pytest.approx(b["spearman_ic"])



def test_quantile_report_recovers_monotone_signal_and_top_bottom_spread():
    n = 200
    target = np.linspace(-1.0, 1.0, n)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "family": "monotone",
        "prediction": target,
        "target": target,
    })
    result = regime_stability_report(
        frame, net_return_column=None
    )
    assert next(row for row in result if row["regime"] == "__all__")["spearman_ic"] == pytest.approx(1.0)
    from alphaforge.robustness import quantile_spread_report
    quantiles = quantile_spread_report(frame, min_observations=50)
    spread = next(row for row in quantiles if row["bucket"] == "top_minus_bottom")
    assert spread["top_minus_bottom_target"] > 1.0
    assert len([row for row in quantiles if row["bucket"].startswith("Q")]) == 5


def test_quantile_report_handles_ties_and_degenerate_scores():
    from alphaforge.robustness import quantile_spread_report
    n = 60
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "family": "constant",
        "prediction": 1.0,
        "target": np.arange(n, dtype=float),
    })
    result = quantile_spread_report(frame, min_observations=50)
    assert len(result) == 1
    assert result[0]["status"] == "degenerate_prediction"
    assert np.isnan(result[0]["top_minus_bottom_target"])


def test_quantile_report_marks_small_samples_and_validates_inputs():
    from alphaforge.robustness import quantile_spread_report
    n = 20
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="min"),
        "prediction": np.arange(n),
        "target": np.arange(n),
    })
    result = quantile_spread_report(frame, group_columns=(), min_observations=20)
    assert result[0]["status"] == "insufficient_sample"
    with pytest.raises(ValueError):
        quantile_spread_report(frame, group_columns=(), n_quantiles=1)

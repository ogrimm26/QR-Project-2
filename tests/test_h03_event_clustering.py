import numpy as np
import pandas as pd

from alphaforge.h03_event_clustering import (
    build_event_state_bars,
    run_event_clustering_experiment,
)


def _trades(n_bars=420, seed=31):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-01-01", tz="UTC")
    for bar in range(n_bars):
        # Bursty activity alternates with quieter periods.
        count = int(rng.poisson(12 if (bar // 30) % 2 else 3))
        for _ in range(count):
            price *= np.exp(rng.normal(0, 0.00015))
            timestamps.append(start + pd.Timedelta(seconds=bar * 60 + int(rng.integers(0, 59))))
            prices.append(price)
            sizes.append(float(rng.lognormal(-1, 0.3)))
            sides.append(int(rng.choice([-1, 1])))
    return pd.DataFrame({"timestamp": timestamps, "price": prices,
                         "size": sizes, "side": sides})


def test_event_state_features_are_finite_and_causal():
    trades = _trades(100)
    bars = build_event_state_bars(trades, bar_seconds=60, decay_seconds=240)
    assert bars.index.is_monotonic_increasing
    assert {"event_intensity", "liquidity_resilience_proxy",
            "intensity_x_resilience"}.issubset(bars.columns)
    assert (bars["event_intensity"] >= 0).all()
    assert bars["liquidity_resilience_proxy"].dropna().between(0, 10).all()
    # Adding future observations must not alter the already-computed prefix.
    cutoff = trades["timestamp"].iloc[len(trades)//2].floor("min")
    prefix_trades = trades[trades["timestamp"] < cutoff]
    prefix = build_event_state_bars(prefix_trades, 60, 240)
    combined = build_event_state_bars(trades, 60, 240)
    pd.testing.assert_series_equal(
        prefix["event_intensity"],
        combined.loc[prefix.index, "event_intensity"],
    )


def test_empty_clock_intervals_are_retained():
    trades = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01T00:00:01Z", "2026-01-01T00:03:01Z"]),
        "price": [100.0, 101.0], "size": [1.0, 1.0], "side": [1, -1],
    })
    bars = build_event_state_bars(trades, 60)
    assert len(bars) == 4
    assert bars["event_count"].iloc[1:3].eq(0).all()


def test_h03_walk_forward_pipeline_returns_expected_families():
    predictions, report = run_event_clustering_experiment(
        _trades(), bar_seconds=60, horizon=1, n_splits=3, min_train_bars=40
    )
    assert report["status"] == "completed"
    assert set(predictions["family"]) == {
        "baseline", "event_intensity", "state_interaction"
    }
    assert all(0 <= x["directional_accuracy"] <= 1 for x in report["results"])
    assert all("bh_q_value" in x for x in report["results"])


def test_invalid_side_is_rejected():
    trades = _trades(10)
    trades.loc[0, "side"] = 0
    try:
        build_event_state_bars(trades)
    except ValueError as exc:
        assert "side" in str(exc)
    else:
        raise AssertionError("invalid side accepted")



def test_h03_rejects_long_coverage_gaps_and_nonfinite_trades():
    trades = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01T00:00:01Z", "2026-01-01T08:00:01Z"
        ]),
        "price": [100.0, 101.0], "size": [1.0, 1.0], "side": [1, -1],
    })
    try:
        build_event_state_bars(trades, 60)
    except ValueError as exc:
        assert "coverage gap" in str(exc)
    else:
        raise AssertionError("long coverage gap was accepted")
    trades["timestamp"] = pd.to_datetime([
        "2026-01-01T00:00:01Z", "2026-01-01T00:01:01Z"
    ])
    trades.loc[1, "price"] = np.inf
    try:
        build_event_state_bars(trades, 60)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("non-finite trade price was accepted")

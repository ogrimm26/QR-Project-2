import numpy as np
import pandas as pd

from alphaforge.h16_intraday_seasonality import (
    build_intraday_seasonality_features,
    run_intraday_seasonality_experiment,
)
from alphaforge.h17_liquidity_commonality import (
    build_liquidity_commonality_panel,
    run_liquidity_commonality_experiment,
)
from alphaforge.h18_message_pressure import build_message_pressure_features


def _intraday_trades(days=12):
    rows = []
    start = pd.Timestamp("2026-01-01", tz="UTC")
    price = 100.0
    rng = np.random.default_rng(31)
    for day in range(days):
        for hour in range(24):
            count = 1 + (day + hour) % 3
            for event in range(count):
                price *= np.exp(rng.normal(0, 0.0002))
                rows.append((start + pd.Timedelta(days=day, hours=hour, seconds=10+event),
                             price, float(1 + event), int(rng.choice([-1, 1]))))
    return pd.DataFrame(rows, columns=["timestamp", "price", "size", "side"])


def _daily_bars(seed, n=620):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.012, n)
    close = 100 * np.exp(np.cumsum(returns))
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "open": close * (1 + rng.normal(0, 0.002, n)),
        "high": close * (1 + np.abs(rng.normal(0, 0.006, n))),
        "low": close * (1 - np.abs(rng.normal(0, 0.006, n))),
        "close": close,
        "volume": rng.lognormal(8, 0.7, n),
    })


def test_h16_seasonal_reference_is_prefix_causal():
    trades = _intraday_trades()
    kwargs = {"bar_seconds": 3600, "lookback_days": 8, "min_history_days": 3}
    full = build_intraday_seasonality_features(trades, **kwargs)
    cutoff = pd.Timestamp("2026-01-08T12:00:00Z")
    prefix = build_intraday_seasonality_features(
        trades[trades.timestamp < cutoff], **kwargs
    )
    pd.testing.assert_frame_equal(
        prefix, full.loc[prefix.index, prefix.columns], check_freq=False
    )
    assert full["event_count_tod_z"].notna().sum() > 0
    assert np.isfinite(full.loc[pd.Timestamp("2026-01-04T00:00:00Z"), "event_count_tod_z"])


def test_h16_walk_forward_reports_paired_incremental_tests():
    predictions, report = run_intraday_seasonality_experiment(
        _intraday_trades(16), bar_seconds=3600, horizon=1, n_splits=3,
        min_train_bars=50, lookback_days=8, min_history_days=3,
    )
    assert report["status"] == "completed"
    assert set(predictions.family) == {
        "baseline", "raw_activity", "seasonality_adjusted"
    }
    assert report["paired_comparisons_vs_baseline"]


def test_h17_commonality_panel_is_prefix_causal_and_cross_sectional():
    assets = {name: _daily_bars(seed) for name, seed in zip("ABCD", [1, 2, 3, 4])}
    full = build_liquidity_commonality_panel(assets, rolling_window=40, min_periods=15)
    cutoff = pd.Timestamp("2025-06-01")
    prefix_assets = {
        name: frame[frame.date < cutoff].copy() for name, frame in assets.items()
    }
    prefix = build_liquidity_commonality_panel(
        prefix_assets, rolling_window=40, min_periods=15
    )
    pd.testing.assert_frame_equal(
        prefix, full.loc[prefix.index, prefix.columns], check_freq=False
    )
    assert full["common_liquidity_stress"].notna().sum() > 100


def test_h17_experiment_compares_commonality_with_target_baseline():
    assets = {name: _daily_bars(seed) for name, seed in zip("ABCD", [11, 12, 13, 14])}
    predictions, report = run_liquidity_commonality_experiment(
        assets, "A", horizon=3, n_splits=3, min_train=80,
        rolling_window=40, min_assets=3,
    )
    assert report["status"] == "completed"
    assert set(predictions.family) == {"baseline", "commonality"}
    assert "A" not in report["peer_assets"]
    assert report["target_excluded_from_common_factor"]
    assert report["paired_comparisons_vs_baseline"]
    assert all(np.isnan(row["directional_accuracy"]) for row in report["results"])


def test_h18_message_pressure_reverses_cancel_sign_and_is_causal():
    rows = []
    start = pd.Timestamp("2026-05-01", tz="UTC")
    for minute in range(100):
        rows.append((start + pd.Timedelta(minutes=minute, seconds=1),
                     "high_speed", "add", 1, 2.0, np.nan))
        rows.append((start + pd.Timedelta(minutes=minute, seconds=2),
                     "high_speed", "cancel", 1, 0.5, np.nan))
        rows.append((start + pd.Timedelta(minutes=minute, seconds=3),
                     "high_speed", "update", 1, np.nan, 0.25))
        rows.append((start + pd.Timedelta(minutes=minute, seconds=4),
                     "other", "aggressive", -1, 1.0, np.nan))
    events = pd.DataFrame(rows, columns=[
        "timestamp", "participant_class", "event_type", "side", "size", "size_delta"
    ])
    full = build_message_pressure_features(events, window=20, min_periods=5)
    assert np.allclose(full["high_speed_net_pressure"], 1.75)
    cutoff = start + pd.Timedelta(minutes=70)
    prefix = build_message_pressure_features(
        events[events.timestamp < cutoff], window=20, min_periods=5
    )
    pd.testing.assert_frame_equal(
        prefix, full.loc[prefix.index, prefix.columns], check_freq=False
    )


def test_h18_requires_participant_classified_message_data():
    events = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20, freq="min"),
        "event_type": ["aggressive"] * 20,
        "side": [1] * 20,
        "size": [1.0] * 20,
    })
    try:
        build_message_pressure_features(events)
    except ValueError as exc:
        assert "participant_class" in str(exc)
    else:
        raise AssertionError("unclassified messages were accepted")



def test_h16_rejects_long_gaps_that_could_be_missing_archive_chunks():
    trades = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01T00:00:01Z", "2026-01-01T08:00:01Z"
        ]),
        "price": [100.0, 101.0], "size": [1.0, 1.0], "side": [1, -1],
    })
    try:
        build_intraday_seasonality_features(
            trades, bar_seconds=3600, lookback_days=8, min_history_days=3
        )
    except ValueError as exc:
        assert "coverage gap" in str(exc)
    else:
        raise AssertionError("long archive gap was silently treated as zero activity")



def test_h18_rejects_long_message_feed_coverage_gaps():
    events = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01T00:00:01Z", "2026-01-01T02:00:01Z"
        ]),
        "participant_class": ["high_speed", "high_speed"],
        "event_type": ["aggressive", "aggressive"],
        "side": [1, -1],
        "size": [1.0, 1.0],
    })
    try:
        build_message_pressure_features(events, window=20, min_periods=5)
    except ValueError as exc:
        assert "coverage gap" in str(exc)
    else:
        raise AssertionError("long message-feed gap was silently zero-filled")

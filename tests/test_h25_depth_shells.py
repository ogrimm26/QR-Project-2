import numpy as np
import pandas as pd
import pytest

from alphaforge.bybit_orderbook import replay_bybit_orderbook
from alphaforge.h25_depth_shells import (
    DEPTH_SHELLS,
    build_h25_depth_shell_features,
)


def _deep_snapshot(ts=1000, levels=100):
    bids = [[str(1000 - i), str(i + 1)] for i in range(levels)]
    asks = [[str(1002 + i), str(2 * (i + 1))] for i in range(levels)]
    return {
        "type": "snapshot", "ts": ts, "cts": ts - 1,
        "data": {"s": "BTCUSDT", "b": bids, "a": asks, "u": 100, "seq": 500},
    }


def test_h25_shell_feature_builder_preserves_timestamp_and_shells():
    book, _ = replay_bybit_orderbook([_deep_snapshot()], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert features.loc[0, "decision_timestamp_ms"] == 999
    assert features.loc[0, "symbol"] == "BTCUSDT"
    assert list(DEPTH_SHELLS) == [(1, 1), (2, 5), (6, 10), (11, 50), (51, 100)]
    for lower, upper in DEPTH_SHELLS:
        column = f"depth_shell_{lower}_{upper}_imbalance"
        assert np.isfinite(features.loc[0, column])
        assert -1.0 <= features.loc[0, column] <= 1.0


def test_h25_truncated_shells_remain_missing_not_partial():
    book, _ = replay_bybit_orderbook([_deep_snapshot(levels=20)], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert np.isfinite(features.loc[0, "depth_shell_6_10_imbalance"])
    assert np.isnan(features.loc[0, "depth_shell_11_50_imbalance"])
    assert np.isnan(features.loc[0, "depth_shell_51_100_imbalance"])


def test_h25_invalid_book_rows_are_retained_but_features_are_missing():
    event = _deep_snapshot()
    event["data"]["a"][0][0] = event["data"]["b"][0][0]
    book, _ = replay_bybit_orderbook([event], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert len(features) == 1
    assert not features.loc[0, "book_valid"]
    assert features.filter(like="_imbalance").isna().all().all()


def test_h25_rejects_duplicate_sample_keys_and_missing_columns():
    book, _ = replay_bybit_orderbook(
        [_deep_snapshot(), _deep_snapshot(ts=2000)],
        depth_levels=100, sample_every_ms=1,
    )
    with pytest.raises(ValueError, match="unique"):
        build_h25_depth_shell_features(pd.concat([book, book], ignore_index=True))
    with pytest.raises(ValueError, match="missing columns"):
        build_h25_depth_shell_features(pd.DataFrame({"symbol": ["BTCUSDT"]}))



def test_h25_shell_features_are_prefix_causal():
    events = [
        _deep_snapshot(ts=1000 + index * 1000)
        for index in range(8)
    ]
    original_book, _ = replay_bybit_orderbook(
        events, depth_levels=100, sample_every_ms=1
    )
    altered_events = [
        _deep_snapshot(ts=1000 + index * 1000)
        for index in range(8)
    ]
    for event in altered_events[5:]:
        event["data"]["b"][50][1] = "999999"
        event["data"]["a"][50][1] = "1"
    altered_book, _ = replay_bybit_orderbook(
        altered_events, depth_levels=100, sample_every_ms=1
    )
    original = build_h25_depth_shell_features(original_book)
    altered = build_h25_depth_shell_features(altered_book)
    columns = [column for column in original if "depth_shell_" in column]
    pd.testing.assert_frame_equal(
        original.loc[:4, columns],
        altered.loc[:4, columns],
    )


def test_h25_shell_feature_builder_rejects_nonfinite_timestamp():
    book, _ = replay_bybit_orderbook(
        [_deep_snapshot()], depth_levels=100, sample_every_ms=1
    )
    book["alignment_timestamp_ms"] = book["alignment_timestamp_ms"].astype(float)
    book.loc[0, "alignment_timestamp_ms"] = np.inf
    with pytest.raises(ValueError, match="timestamps must be finite"):
        build_h25_depth_shell_features(book)

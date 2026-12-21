import io
import json
import zipfile

import numpy as np
import pytest

from alphaforge.bybit_orderbook import (
    download_bybit_orderbook_archives,
    iter_bybit_orderbook_archive,
    load_bybit_orderbook_archive,
    parse_bybit_archive_listing,
    replay_bybit_orderbook,
)


def _snapshot(ts=1000, update_id=100, sequence=500, symbol="BTCUSDT"):
    return {
        "topic": "orderbook.200.BTCUSDT",
        "type": "snapshot",
        "ts": ts,
        "cts": ts - 1,
        "data": {
            "s": symbol,
            "b": [["100", "5"], ["99", "4"], ["98", "3"]],
            "a": [["101", "6"], ["102", "7"], ["103", "8"]],
            "u": update_id,
            "seq": sequence,
        },
    }


def _delta(ts, update_id, sequence, *, bids=None, asks=None):
    return {
        "topic": "orderbook.200.BTCUSDT",
        "type": "delta",
        "ts": ts,
        "cts": ts - 1,
        "data": {
            "s": "BTCUSDT",
            "b": bids or [],
            "a": asks or [],
            "u": update_id,
            "seq": sequence,
        },
    }


def _zip_bytes(events):
    payload = "\n".join(json.dumps(event) for event in events).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("BTCUSDT.data", payload)
    return buffer.getvalue()


def test_parse_archive_listing_matches_exact_symbol_and_date():
    html = """
    <a href="2025-08-20_BTCUSDT_ob500.data.zip">old</a>
    <a href="2025-08-21_BTCUSDT_ob200.data.zip">new</a>
    <a href="2025-08-21_ETHUSDT_ob200.data.zip">other symbol</a>
    <a href="not-an-archive.zip">noise</a>
    """
    result = parse_bybit_archive_listing(html, "BTCUSDT")

    assert result["2025-08-20"][0]["depth"] == 500
    assert result["2025-08-21"][0]["depth"] == 200
    assert len(result) == 2


def test_replay_applies_deltas_and_computes_l2_metrics():
    events = [
        _snapshot(),
        _delta(1100, 101, 501, bids=[["100", "0"], ["99.5", "7"]], asks=[["101", "8"]]),
        _delta(1200, 102, 502, asks=[["100.5", "2"]]),
    ]
    frame, report = replay_bybit_orderbook(
        events, depth_levels=3, sample_every_ms=1
    )

    assert report["status"] == "completed"
    assert report["valid_sampled_rows"] == 3
    assert frame["book_valid"].all()
    last = frame.iloc[-1]
    assert last["best_bid"] == pytest.approx(99.5)
    assert last["best_ask"] == pytest.approx(100.5)
    assert last["mid_price"] == pytest.approx(100.0)
    assert last["spread_bps"] == pytest.approx(100.0)
    assert last["bid_depth_1"] == pytest.approx(7.0)
    assert last["ask_depth_1"] == pytest.approx(2.0)
    assert last["depth_imbalance_1"] == pytest.approx(5 / 9)
    assert last["book_update_id"] == 102
    assert last["matching_engine_timestamp_ms"] == 1199
    assert last["alignment_timestamp_ms"] == 1199
    assert last["alignment_clock"] == "matching_engine"


def test_update_gap_invalidates_book_until_next_snapshot():
    events = [
        _snapshot(),
        _delta(1100, 101, 501, bids=[["100", "4"]]),
        _delta(1200, 103, 503, bids=[["99", "5"]]),
        _delta(1300, 104, 504, asks=[["101", "7"]]),
        _snapshot(ts=1400, update_id=1, sequence=600),
    ]
    frame, report = replay_bybit_orderbook(
        events, depth_levels=5, sample_every_ms=1
    )

    assert report["update_gaps"] == 1
    assert report["orphan_deltas"] == 1
    assert frame["book_valid"].tolist() == [True, True, False, False, True]
    assert np.isnan(frame.iloc[2]["mid_price"])
    assert frame.iloc[-1]["mid_price"] == pytest.approx(100.5)


def test_duplicate_and_stale_update_ids_are_ignored():
    events = [
        _snapshot(),
        _delta(1100, 101, 501, bids=[["100", "8"]]),
        _delta(1200, 101, 501, bids=[["100", "99"]]),
        _delta(1300, 100, 500, bids=[["100", "88"]]),
        _delta(1400, 102, 502, bids=[["99", "10"]]),
    ]
    frame, report = replay_bybit_orderbook(
        events, depth_levels=5, sample_every_ms=1
    )

    assert report["duplicates"] == 1
    assert report["stale_events"] == 1
    assert frame.iloc[-1]["best_bid_quantity"] == pytest.approx(8.0)


def test_sequence_regression_invalidates_book_until_snapshot():
    events = [
        _snapshot(),
        _delta(1100, 101, 499, bids=[["100", "8"]]),
        _delta(1200, 102, 500, bids=[["99", "8"]]),
        _snapshot(ts=1300, update_id=1, sequence=600),
    ]
    frame, report = replay_bybit_orderbook(
        events, depth_levels=5, sample_every_ms=1
    )

    assert report["sequence_regressions"] == 1
    assert report["orphan_deltas"] == 1
    assert frame["book_valid"].tolist() == [True, False, False, True]


def test_crossed_snapshot_is_rejected_and_not_used_for_features():
    event = _snapshot()
    event["data"]["a"] = [["99", "1"]]
    frame, report = replay_bybit_orderbook(
        [event], depth_levels=5, sample_every_ms=1
    )

    assert report["invalid_books"] == 1
    assert report["valid_sampled_rows"] == 0
    assert not frame.iloc[0]["book_valid"]
    assert np.isnan(frame.iloc[0]["mid_price"])


def test_replay_rejects_mixed_symbols_and_bad_configuration():
    with pytest.raises(ValueError, match="exactly one symbol"):
        replay_bybit_orderbook([
            _snapshot(),
            _snapshot(ts=1100, update_id=101, sequence=501, symbol="ETHUSDT"),
        ])
    with pytest.raises(ValueError, match="between 1 and 500"):
        replay_bybit_orderbook([_snapshot()], depth_levels=501)
    with pytest.raises(ValueError, match="positive"):
        replay_bybit_orderbook([_snapshot()], sample_every_ms=0)


def test_archive_reader_streams_jsonl_and_replay(tmp_path):
    path = tmp_path / "sample.data.zip"
    path.write_bytes(_zip_bytes([_snapshot(), _delta(1100, 101, 501)]))

    events = list(iter_bybit_orderbook_archive(path))
    frame, report = load_bybit_orderbook_archive(
        path, depth_levels=5, sample_every_ms=1
    )

    assert len(events) == 2
    assert report["events"] == 2
    assert report["status"] == "completed"
    assert len(frame) == 2


class _FakeResponse:
    def __init__(self, *, text="", payload=b""):
        self.text = text
        self.payload = payload

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        for start in range(0, len(self.payload), chunk_size):
            yield self.payload[start:start + chunk_size]

    def close(self):
        return None


class _FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if "BTCUSDT/" in url and url.endswith("/"):
            return _FakeResponse(text=(
                '<a href="2026-08-01_BTCUSDT_ob200.data.zip">archive</a>'
            ))
        return _FakeResponse(payload=self.payload)


def test_download_streams_crc_checks_and_records_sha256(tmp_path):
    payload = _zip_bytes([_snapshot()])
    session = _FakeSession(payload)
    results = download_bybit_orderbook_archives(
        "BTCUSDT",
        "2026-08-01",
        "2026-08-01",
        market="linear",
        depth="auto",
        output_dir=tmp_path,
        session=session,
    )

    assert results[0]["status"] == "downloaded"
    assert results[0]["bytes"] == len(payload)
    assert len(results[0]["sha256"]) == 64
    archive_path = tmp_path / "linear" / "BTCUSDT" / "2026-08-01_BTCUSDT_ob200.data.zip"
    assert archive_path.exists()
    manifest = json.loads(
        (tmp_path / "linear" / "BTCUSDT" / "manifest.json").read_text()
    )
    assert manifest[0]["sha256"] == results[0]["sha256"]
    run_manifest = json.loads(
        (tmp_path / "linear" / "BTCUSDT" / "download_run.json").read_text()
    )
    assert run_manifest["results"][0]["status"] == "downloaded"
    assert len(session.calls) == 2


def test_download_records_missing_archive_without_requesting_file(tmp_path):
    session = _FakeSession(b"")
    session.get = lambda url, **kwargs: _FakeResponse(text="<html></html>")
    results = download_bybit_orderbook_archives(
        "BTCUSDT", "2026-08-01", "2026-08-01",
        output_dir=tmp_path, session=session,
    )
    assert results[0]["status"] == "not_found"


def test_spot_rejects_unsupported_500_level_archive():
    with pytest.raises(ValueError, match="spot archive depth"):
        download_bybit_orderbook_archives(
            "BTCUSDT", "2026-08-01", "2026-08-01",
            market="spot", depth="500", session=_FakeSession(b""),
        )


def test_snapshot_without_matching_engine_time_uses_message_clock_fallback():
    event = _snapshot()
    event["cts"] = None
    frame, _report = replay_bybit_orderbook(
        [event], depth_levels=5, sample_every_ms=1
    )

    assert frame.iloc[0]["alignment_timestamp_ms"] == 1000
    assert frame.iloc[0]["alignment_clock"] == "message_fallback"



def _deep_snapshot(ts=1000, update_id=100, sequence=500, levels=100):
    bids = [[str(1000 - index), str(index + 1)] for index in range(levels)]
    asks = [[str(1002 + index), str(2 * (index + 1))] for index in range(levels)]
    event = _snapshot(ts=ts, update_id=update_id, sequence=sequence)
    event["data"]["b"] = bids
    event["data"]["a"] = asks
    return event


def test_disjoint_depth_shell_notionals_reconcile_and_are_non_overlapping():
    frame, report = replay_bybit_orderbook(
        [_deep_snapshot()], depth_levels=100, sample_every_ms=1
    )
    row = frame.iloc[0]
    assert report["valid_sampled_rows"] == 1

    shell_ranges = ((1, 1), (2, 5), (6, 10), (11, 50), (51, 100))
    bid_shell_total = 0.0
    ask_shell_total = 0.0
    for lower, upper in shell_ranges:
        prefix = f"depth_shell_{lower}_{upper}"
        expected_bid = sum(
            (1000 - index) * (index + 1)
            for index in range(lower - 1, upper)
        )
        expected_ask = sum(
            (1002 + index) * (2 * (index + 1))
            for index in range(lower - 1, upper)
        )
        assert row[f"{prefix}_bid_notional"] == pytest.approx(expected_bid)
        assert row[f"{prefix}_ask_notional"] == pytest.approx(expected_ask)
        expected_imbalance = (expected_bid - expected_ask) / (expected_bid + expected_ask)
        assert row[f"{prefix}_imbalance"] == pytest.approx(expected_imbalance)
        bid_shell_total += row[f"{prefix}_bid_notional"]
        ask_shell_total += row[f"{prefix}_ask_notional"]

    expected_bid_total = sum(
        (1000 - index) * (index + 1) for index in range(100)
    )
    expected_ask_total = sum(
        (1002 + index) * (2 * (index + 1)) for index in range(100)
    )
    assert bid_shell_total == pytest.approx(expected_bid_total)
    assert ask_shell_total == pytest.approx(expected_ask_total)
    assert row["depth_shell_1_1_imbalance"] != row["depth_shell_51_100_imbalance"]


def test_disjoint_depth_shells_fail_closed_for_truncated_depth():
    frame, _ = replay_bybit_orderbook(
        [_deep_snapshot(levels=20)], depth_levels=100, sample_every_ms=1
    )
    row = frame.iloc[0]
    assert np.isfinite(row["depth_shell_1_1_imbalance"])
    assert np.isfinite(row["depth_shell_11_50_imbalance"]) is False
    assert np.isnan(row["depth_shell_51_100_imbalance"])
    assert np.isnan(row["depth_shell_51_100_bid_notional"])


def test_disjoint_depth_shells_are_nan_for_invalid_book_rows():
    event = _deep_snapshot()
    event["data"]["a"][0][0] = event["data"]["b"][0][0]
    frame, _ = replay_bybit_orderbook([event], depth_levels=100, sample_every_ms=1)
    row = frame.iloc[0]
    assert not row["book_valid"]
    for lower, upper in ((1, 1), (2, 5), (6, 10), (11, 50), (51, 100)):
        assert np.isnan(row[f"depth_shell_{lower}_{upper}_imbalance"])

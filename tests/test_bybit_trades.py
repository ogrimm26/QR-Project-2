import gzip
import json

import numpy as np
import pandas as pd
import pytest

from alphaforge.bybit_trades import (
    aggregate_bybit_trade_bars,
    download_bybit_trade_archives,
    load_bybit_trade_archive,
    merge_bybit_trade_bars_with_book,
    parse_bybit_trade_listing,
    regularize_bybit_trade_bars,
)


TRADE_HEADER = (
    "timestamp,symbol,side,size,price,tickDirection,trdMatchID,"
    "grossValue,homeNotional,foreignNotional,RPI\n"
)


def _csv_gzip(rows, *, include_rpi=True):
    if include_rpi:
        header = TRADE_HEADER
    else:
        header = TRADE_HEADER.replace(",RPI\n", "\n")
        rows = [",".join(row.split(",")[:-1]) for row in rows]
    payload = header + "\n".join(rows) + "\n"
    return gzip.compress(payload.encode())


def _row(timestamp, side, size, price, trade_id, *, rpi=0):
    return (
        f"{timestamp},BTCUSDT,{side},{size},{price},PlusTick,{trade_id},"
        f"{price * size},{size},{price * size},{rpi}"
    )


def test_parse_bybit_trade_listing_matches_symbol_and_date():
    html = """
    <a href="BTCUSDT2026-08-01.csv.gz">first</a>
    <a href="BTCUSDT2026-08-02.csv.gz">second</a>
    <a href="ETHUSDT2026-08-01.csv.gz">other symbol</a>
    <a href="BTCUSDT2026-08-01.csv">wrong extension</a>
    """
    result = parse_bybit_trade_listing(html, "BTCUSDT", market="linear")

    assert result == {
        "2026-08-01": "BTCUSDT2026-08-01.csv.gz",
        "2026-08-02": "BTCUSDT2026-08-02.csv.gz",
    }


def test_load_normalizes_seconds_to_microseconds_sorts_and_deduplicates(tmp_path):
    path = tmp_path / "BTCUSDT2026-08-01.csv.gz"
    duplicate = _row(1_800_000_000.100, "Buy", 2, 101, "trade-2")
    earlier = _row(1_800_000_000.050, "Sell", 1, 100, "trade-1", rpi=1)
    path.write_bytes(_csv_gzip([duplicate, earlier, duplicate]))

    trades = load_bybit_trade_archive(
        path, expected_symbol="BTCUSDT", chunksize=1
    )

    assert len(trades) == 2
    assert trades["trade_id"].tolist() == ["trade-1", "trade-2"]
    assert trades["timestamp_us"].tolist() == [
        1_800_000_000_050_000,
        1_800_000_000_100_000,
    ]
    assert trades["timestamp_ms"].tolist() == [
        1_800_000_000_050,
        1_800_000_000_100,
    ]
    assert trades["aggressor_sign"].tolist() == [-1, 1]
    assert trades["signed_size"].tolist() == [-1.0, 2.0]
    assert trades["is_rpi"].tolist() == [True, False]


def test_load_supports_older_archives_without_rpi_column(tmp_path):
    path = tmp_path / "BTCUSDT2026-08-01.csv.gz"
    row = _row(1_800_000_000.0, "Buy", 1, 100, "trade-1")
    path.write_bytes(_csv_gzip([row], include_rpi=False))

    trades = load_bybit_trade_archive(path)

    assert len(trades) == 1
    assert pd.isna(trades.iloc[0]["RPI"])
    assert not trades.iloc[0]["is_rpi"]


def test_load_rejects_wrong_symbol_side_and_missing_trade_id(tmp_path):
    path = tmp_path / "wrong-symbol.csv.gz"
    row = _row(1_800_000_000.0, "Buy", 1, 100, "trade-1").replace(
        "BTCUSDT", "ETHUSDT"
    )
    path.write_bytes(_csv_gzip([row]))
    with pytest.raises(ValueError, match="symbol mismatch"):
        load_bybit_trade_archive(path, expected_symbol="BTCUSDT")

    bad_side = _row(1_800_000_000.0, "Unknown", 1, 100, "trade-1")
    path.write_bytes(_csv_gzip([bad_side]))
    with pytest.raises(ValueError, match="side must be"):
        load_bybit_trade_archive(path)

    missing_id = _row(1_800_000_000.0, "Buy", 1, 100, "")
    path.write_bytes(_csv_gzip([missing_id]))
    with pytest.raises(ValueError, match="match IDs"):
        load_bybit_trade_archive(path)


def test_load_rejects_conflicting_duplicate_match_ids(tmp_path):
    path = tmp_path / "conflict.csv.gz"
    first = _row(1_800_000_000.0, "Buy", 1, 100, "same-id")
    second = _row(1_800_000_000.0, "Buy", 2, 100, "same-id")
    path.write_bytes(_csv_gzip([first, second]))

    with pytest.raises(ValueError, match="conflicting rows"):
        load_bybit_trade_archive(path)


def test_aggregate_trade_bars_preserves_taker_sign_and_rpi_counts(tmp_path):
    path = tmp_path / "BTCUSDT2026-08-01.csv.gz"
    rows = [
        _row(1_800_000_000.100, "Buy", 2, 101, "trade-1", rpi=1),
        _row(1_800_000_000.500, "Sell", 1, 100, "trade-2", rpi=0),
        _row(1_800_000_001.100, "Sell", 3, 99, "trade-3", rpi=0),
    ]
    path.write_bytes(_csv_gzip(rows))
    trades = load_bybit_trade_archive(path)

    bars = aggregate_bybit_trade_bars(trades, bar_seconds=1)

    assert len(bars) == 2
    first = bars.iloc[0]
    assert first["bar_end_timestamp_ms"] == first["timestamp_ms"] + 1000
    assert first["open"] == 101
    assert first["high"] == 101
    assert first["low"] == 100
    assert first["close"] == 100
    assert first["volume"] == 3
    assert first["signed_volume"] == 1
    assert first["buy_volume"] == 2
    assert first["sell_volume"] == 1
    assert first["home_notional"] == 3
    assert first["signed_home_notional"] == 1
    assert first["foreign_notional"] == 302
    assert first["signed_foreign_notional"] == 102
    assert first["trade_count"] == 2
    assert first["signed_trade_count"] == 0
    assert first["rpi_trade_count"] == 1
    assert first["known_non_rpi_trade_count"] == 1
    assert first["rpi_signed_volume"] == 2
    assert first["non_rpi_signed_volume"] == -1
    assert first["unknown_rpi_signed_volume"] == 0


def test_book_join_is_backward_only_and_keeps_invalid_gap_marker():
    trade_bars = pd.DataFrame({
        "timestamp_ms": [1500, 2500],
        "symbol": ["BTCUSDT", "BTCUSDT"],
        "close": [100.0, 101.0],
    })
    book = pd.DataFrame({
        "alignment_timestamp_ms": [1000, 2000, 3000],
        "symbol": ["BTCUSDT"] * 3,
        "book_valid": [True, False, True],
        "mid_price": [99.0, np.nan, 102.0],
        "depth_imbalance_5": [0.2, np.nan, -0.1],
    })

    merged = merge_bybit_trade_bars_with_book(
        trade_bars, book, tolerance_ms=1000
    )

    assert merged["book_timestamp_ms"].tolist() == [1000, 2000]
    assert merged["book_age_ms"].tolist() == [500, 500]
    assert merged["book_valid"].tolist() == [True, False]
    assert merged.iloc[0]["mid_price"] == 99.0
    assert np.isnan(merged.iloc[1]["mid_price"])


def test_book_join_rejects_cross_venue_symbol_mismatch():
    trade_bars = pd.DataFrame({
        "timestamp_ms": [1500], "symbol": ["BTCUSDT"],
    })
    book = pd.DataFrame({
        "alignment_timestamp_ms": [1000],
        "symbol": ["ETHUSDT"],
        "book_valid": [True],
    })
    with pytest.raises(ValueError, match="same single symbol"):
        merge_bybit_trade_bars_with_book(trade_bars, book)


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
        if url.endswith("/BTCUSDT/"):
            return _FakeResponse(text=(
                '<a href="BTCUSDT2026-08-01.csv.gz">archive</a>'
            ))
        return _FakeResponse(payload=self.payload)


def test_download_streams_gzip_checks_crc_and_records_sha256(tmp_path):
    payload = _csv_gzip([
        _row(1_800_000_000.0, "Buy", 1, 100, "trade-1")
    ])
    session = _FakeSession(payload)
    results = download_bybit_trade_archives(
        "BTCUSDT",
        "2026-08-01",
        "2026-08-01",
        market="linear",
        output_dir=tmp_path,
        session=session,
    )

    assert results[0]["status"] == "downloaded"
    assert results[0]["bytes"] == len(payload)
    assert len(results[0]["sha256"]) == 64
    target = (
        tmp_path / "linear" / "BTCUSDT" / "BTCUSDT2026-08-01.csv.gz"
    )
    assert target.exists()
    manifest = json.loads(
        (tmp_path / "linear" / "BTCUSDT" / "manifest.json").read_text()
    )
    assert manifest[0]["sha256"] == results[0]["sha256"]
    run = json.loads(
        (tmp_path / "linear" / "BTCUSDT" / "download_run.json").read_text()
    )
    assert run["results"][0]["status"] == "downloaded"
    assert len(session.calls) == 2


def test_download_records_missing_dates_and_rejects_spot(tmp_path):
    session = _FakeSession(b"")
    session.get = lambda url, **kwargs: _FakeResponse(text="<html></html>")
    results = download_bybit_trade_archives(
        "BTCUSDT", "2026-08-01", "2026-08-01",
        output_dir=tmp_path, session=session,
    )
    assert results[0]["status"] == "not_found"
    with pytest.raises(ValueError, match="linear or inverse"):
        download_bybit_trade_archives(
            "BTCUSDT", "2026-08-01", "2026-08-01",
            market="spot", output_dir=tmp_path, session=session,
        )


def test_book_join_rejects_nonmonotonic_alignment_timestamps():
    trade_bars = pd.DataFrame({
        "timestamp_ms": [1500], "symbol": ["BTCUSDT"],
    })
    book = pd.DataFrame({
        "alignment_timestamp_ms": [2000, 1000],
        "symbol": ["BTCUSDT", "BTCUSDT"],
        "book_valid": [True, True],
    })
    with pytest.raises(ValueError, match="monotonic"):
        merge_bybit_trade_bars_with_book(trade_bars, book)


def test_missing_rpi_is_reported_as_unknown_not_non_rpi(tmp_path):
    path = tmp_path / "BTCUSDT2026-08-01.csv.gz"
    row = _row(1_800_000_000.0, "Sell", 2, 100, "trade-1")
    path.write_bytes(_csv_gzip([row], include_rpi=False))
    trades = load_bybit_trade_archive(path)
    bars = aggregate_bybit_trade_bars(trades, bar_seconds=1)

    assert bars.iloc[0]["unknown_rpi_trade_count"] == 1
    assert bars.iloc[0]["known_non_rpi_trade_count"] == 0
    assert bars.iloc[0]["unknown_rpi_signed_volume"] == -2



def test_book_join_uses_bar_end_not_bar_start_for_decision_time():
    trade_bars = pd.DataFrame({
        "timestamp_ms": [1000],
        "bar_end_timestamp_ms": [2000],
        "symbol": ["BTCUSDT"],
        "close": [100.0],
    })
    book = pd.DataFrame({
        "alignment_timestamp_ms": [1500, 2500],
        "symbol": ["BTCUSDT", "BTCUSDT"],
        "book_valid": [True, True],
        "mid_price": [99.0, 101.0],
    })

    merged = merge_bybit_trade_bars_with_book(
        trade_bars, book, tolerance_ms=1000
    )

    assert merged.iloc[0]["decision_timestamp_ms"] == 2000
    assert merged.iloc[0]["book_timestamp_ms"] == 1500
    assert merged.iloc[0]["book_age_ms"] == 500
    assert merged.iloc[0]["mid_price"] == 99.0



def test_regularizer_creates_zero_flow_rows_without_fabricating_ohlc(tmp_path):
    path = tmp_path / "BTCUSDT2026-08-01.csv.gz"
    rows = [
        _row(1_800_000_000.100, "Buy", 2, 101, "trade-1"),
        _row(1_800_000_002.100, "Sell", 1, 100, "trade-2"),
    ]
    path.write_bytes(_csv_gzip(rows))
    trades = load_bybit_trade_archive(path)
    bars = aggregate_bybit_trade_bars(trades, bar_seconds=1)

    regular = regularize_bybit_trade_bars(bars, bar_seconds=1)

    assert len(regular) == 3
    assert regular["trade_bar_observed"].tolist() == [True, False, True]
    assert regular["trade_count"].tolist() == [1, 0, 1]
    assert regular["volume"].tolist() == [2, 0, 1]
    assert pd.isna(regular.iloc[1]["open"])
    assert regular["bar_end_timestamp_ms"].tolist() == [
        1_800_000_001_000, 1_800_000_002_000, 1_800_000_003_000
    ]


def test_regularizer_rejects_inconsistent_interval():
    bars = pd.DataFrame({
        "timestamp_ms": [1000],
        "bar_end_timestamp_ms": [2000],
        "bar_seconds": [1],
        "symbol": ["BTCUSDT"],
        "trade_count": [1],
    })
    with pytest.raises(ValueError, match="does not match"):
        regularize_bybit_trade_bars(bars, bar_seconds=2)

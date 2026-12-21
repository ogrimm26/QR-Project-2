from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alphaforge.bybit_dataset as dataset
from alphaforge.bybit_dataset import (
    _single_utc_day,
    _validate_consecutive_dates,
    build_bybit_microstructure_dataset,
)
from alphaforge.h25_depth_shells import DEPTH_SHELLS


def test_single_utc_day_requires_finite_timestamps_from_one_day():
    values = pd.Series([1_800_000_000_000, 1_800_000_001_000])
    assert _single_utc_day(values, unit="ms").isoformat() == "2027-01-15"

    spanning = pd.Series([1_800_000_000_000, 1_800_086_400_000])
    with pytest.raises(ValueError, match="exactly one UTC date"):
        _single_utc_day(spanning, unit="ms")
    with pytest.raises(ValueError, match="finite"):
        _single_utc_day(pd.Series([1_800_000_000_000, np.nan]), unit="ms")


def test_archive_dates_must_be_unique_and_consecutive():
    assert _validate_consecutive_dates([
        date(2027, 1, 16), date(2027, 1, 15),
    ]) == [date(2027, 1, 15), date(2027, 1, 16)]
    with pytest.raises(ValueError, match="unique"):
        _validate_consecutive_dates([date(2027, 1, 15)] * 2)
    with pytest.raises(ValueError, match="consecutive"):
        _validate_consecutive_dates([
            date(2027, 1, 15), date(2027, 1, 17),
        ])


def _fake_trades(day_ms, trade_id):
    rows = []
    for index, offset in enumerate((1000, 2000)):
        price = 100.0 + index
        size = 1.0
        timestamp_ms = day_ms + offset
        rows.append({
            "timestamp_us": timestamp_ms * 1000,
            "timestamp_ms": timestamp_ms,
            "timestamp_utc": pd.to_datetime(timestamp_ms, unit="ms", utc=True),
            "symbol": "BTCUSDT",
            "side": "Buy",
            "price": price,
            "size": size,
            "signed_size": size,
            "aggressor_sign": 1,
            "trade_id": f"{trade_id}-{index}",
            "grossValue": price * size,
            "signed_gross_value": price * size,
            "homeNotional": size,
            "signed_home_notional": size,
            "foreignNotional": price * size,
            "signed_foreign_notional": price * size,
            "RPI": 0,
            "is_rpi": False,
            "archive_row": index,
        })
    return pd.DataFrame(rows)


def _fake_book(day_ms):
    rows = []
    for offset in (1000, 2000):
        row = {
            "alignment_timestamp_ms": day_ms + offset,
            "symbol": "BTCUSDT",
            "book_valid": True,
            "mid_price": 100.5,
            "spread_bps": 1.0,
            "microprice_basis_points": 0.1,
            "book_age_ms": 0,
        }
        for lower, upper in DEPTH_SHELLS:
            name = f"depth_shell_{lower}_{upper}"
            row[f"{name}_bid_notional"] = float(upper - lower + 1)
            row[f"{name}_ask_notional"] = float(upper - lower)
            row[f"{name}_imbalance"] = 0.1
        rows.append(row)
    return pd.DataFrame(rows)


def test_multiday_builder_joins_consecutive_archives_and_writes_manifest(
    tmp_path, monkeypatch,
):
    day_one = 1_800_000_000_000
    day_two = day_one + 86_400_000
    trade_paths = [
        tmp_path / "BTCUSDT2027-01-15.csv.gz",
        tmp_path / "BTCUSDT2027-01-16.csv.gz",
    ]
    book_paths = [
        tmp_path / "2027-01-15_BTCUSDT_ob500.data.zip",
        tmp_path / "2027-01-16_BTCUSDT_ob500.data.zip",
    ]
    for path in [*trade_paths, *book_paths]:
        path.write_bytes(b"fixture archive")

    trade_data = {
        trade_paths[0]: _fake_trades(day_one, "day-one"),
        trade_paths[1]: _fake_trades(day_two, "day-two"),
    }
    book_data = {
        book_paths[0]: _fake_book(day_one),
        book_paths[1]: _fake_book(day_two),
    }
    monkeypatch.setattr(
        dataset, "load_bybit_trade_archive",
        lambda path, expected_symbol=None: trade_data[path],
    )
    monkeypatch.setattr(
        dataset, "load_bybit_orderbook_archive",
        lambda path, depth_levels, sample_every_ms: (
            book_data[path],
            {
                "status": "completed",
                "symbol": "BTCUSDT",
                "valid_sampled_rows": 2,
                "data_timestamp_min_ms": int(book_data[path]["alignment_timestamp_ms"].min()),
                "data_timestamp_max_ms": int(book_data[path]["alignment_timestamp_ms"].max()),
            },
        ),
    )
    captured = {}

    def fake_to_parquet(self, path, index=False):
        captured["panel"] = self.copy()
        Path(path).write_bytes(b"parquet fixture")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    output = tmp_path / "processed"
    report = build_bybit_microstructure_dataset(
        trade_paths, book_paths, output_dir=output, tolerance_ms=1000,
    )

    assert report["status"] == "completed"
    assert report["archive_days"] == ["2027-01-15", "2027-01-16"]
    assert report["trade_rows"] == 4
    assert report["book_sample_rows"] == 4
    assert report["joined_rows"] == 86_402
    assert report["rows_with_valid_book"] > 0
    assert (output / "BTCUSDT_1s_microstructure.parquet").exists()
    shell_columns = [
        f"depth_shell_{lower}_{upper}_imbalance"
        for lower, upper in DEPTH_SHELLS
    ]
    assert set(shell_columns).issubset(captured["panel"].columns)
    assert not any(column.endswith(("_x", "_y")) for column in captured["panel"])
    saved = json.loads(
        (output / "BTCUSDT_1s_microstructure.report.json").read_text()
    )
    assert saved["archive_days"] == report["archive_days"]


def test_multiday_builder_rejects_mismatched_archive_pair_count():
    with pytest.raises(ValueError, match="same non-zero number"):
        build_bybit_microstructure_dataset(["trade.csv.gz"], [])

def test_discover_archive_pairs_selects_deepest_and_sorts_by_date(tmp_path):
    from alphaforge.bybit_dataset import discover_bybit_archive_pairs

    trade_dir = tmp_path / "trades"
    book_dir = tmp_path / "books"
    trade_dir.mkdir()
    book_dir.mkdir()
    for name in (
        "BTCUSDT2027-01-16.csv.gz",
        "BTCUSDT2027-01-15.csv.gz",
        "ETHUSDT2027-01-15.csv.gz",
        "BTCUSDT2027-01-15.csv",
    ):
        (trade_dir / name).write_bytes(b"fixture")
    for name in (
        "2027-01-15_BTCUSDT_ob200.data.zip",
        "2027-01-15_BTCUSDT_ob500.data.zip",
        "2027-01-16_BTCUSDT_ob200.data.zip",
        "2027-01-16_ETHUSDT_ob500.data.zip",
    ):
        (book_dir / name).write_bytes(b"fixture")

    trades, books = discover_bybit_archive_pairs(
        trade_dir, book_dir, symbol="BTCUSDT",
        start_date="2027-01-15", end_date="2027-01-16",
    )

    assert [path.name for path in trades] == [
        "BTCUSDT2027-01-15.csv.gz", "BTCUSDT2027-01-16.csv.gz",
    ]
    assert [path.name for path in books] == [
        "2027-01-15_BTCUSDT_ob500.data.zip",
        "2027-01-16_BTCUSDT_ob200.data.zip",
    ]


def test_discover_archive_pairs_fails_closed_on_missing_date_or_depth(tmp_path):
    from alphaforge.bybit_dataset import discover_bybit_archive_pairs

    trade_dir = tmp_path / "trades"
    book_dir = tmp_path / "books"
    trade_dir.mkdir()
    book_dir.mkdir()
    (trade_dir / "BTCUSDT2027-01-15.csv.gz").write_bytes(b"fixture")
    (book_dir / "2027-01-15_BTCUSDT_ob200.data.zip").write_bytes(b"fixture")

    with pytest.raises(ValueError, match="incomplete archive coverage"):
        discover_bybit_archive_pairs(
            trade_dir, book_dir, symbol="BTCUSDT",
            start_date="2027-01-15", end_date="2027-01-16",
        )
    with pytest.raises(ValueError, match="incomplete archive coverage"):
        discover_bybit_archive_pairs(
            trade_dir, book_dir, symbol="BTCUSDT",
            start_date="2027-01-15", end_date="2027-01-15",
            book_depth=500,
        )

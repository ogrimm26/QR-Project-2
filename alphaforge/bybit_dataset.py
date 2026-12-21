"""Build continuous, same-venue Bybit trade/L2 panels from daily archives."""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
from itertools import pairwise
from collections.abc import Sequence

import pandas as pd

from alphaforge.bybit_orderbook import load_bybit_orderbook_archive
from alphaforge.bybit_trades import (
    aggregate_bybit_trade_bars,
    load_bybit_trade_archive,
    merge_bybit_trade_bars_with_book,
    regularize_bybit_trade_bars,
)
from alphaforge.h25_depth_shells import build_h25_depth_shell_features


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _single_utc_day(values: pd.Series, *, unit: str) -> date:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        raise ValueError("archive timestamps must be finite")
    timestamps = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("archive timestamps cannot be converted to UTC")
    days = timestamps.dt.date.unique()
    if len(days) != 1:
        raise ValueError("each daily archive must contain exactly one UTC date")
    return days[0]


def _validate_consecutive_dates(days: Sequence[date]) -> list[date]:
    ordered = sorted(days)
    if not ordered:
        raise ValueError("at least one daily archive pair is required")
    if len(set(ordered)) != len(ordered):
        raise ValueError("daily archive dates must be unique")
    for previous, current in pairwise(ordered):
        if current != previous + timedelta(days=1):
            raise ValueError(
                "daily archives must cover consecutive UTC dates; "
                "build separate panels for disjoint date ranges"
            )
    return ordered


def discover_bybit_archive_pairs(
    trade_dir: str | Path,
    book_dir: str | Path,
    *,
    symbol: str,
    start_date: str,
    end_date: str,
    book_depth: int | str = "auto",
) -> tuple[list[Path], list[Path]]:
    """Discover exact daily trade/book pairs; fail on missing UTC dates.

    Trade files use SYMBOLYYYY-MM-DD.csv.gz; book files use
    YYYY-MM-DD_SYMBOL_ob200|500.data.zip. Auto selects deepest per date.
    """
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("symbol must be uppercase alphanumeric or hyphenated")
    if book_depth != "auto" and book_depth not in {200, 500, "200", "500"}:
        raise ValueError("book_depth must be 'auto', 200 or 500")
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError("start_date must not be after end_date")

    trade_root, book_root = Path(trade_dir), Path(book_dir)
    trade_pattern = re.compile(
        rf"^{re.escape(symbol)}(?P<day>\\d{{4}}-\\d{{2}}-\\d{{2}})\\.csv\\.gz$"
    )
    book_pattern = re.compile(
        rf"^(?P<day>\\d{{4}}-\\d{{2}}-\\d{{2}})_{re.escape(symbol)}_ob"
        r"(?P<depth>200|500)\\.data\\.zip$"
    )
    trade_by_day: dict[str, Path] = {}
    for path in trade_root.iterdir() if trade_root.exists() else ():
        match = trade_pattern.fullmatch(path.name)
        if match:
            day_key = match.group("day")
            if day_key in trade_by_day:
                raise ValueError(f"duplicate trade archives for {day_key}")
            trade_by_day[day_key] = path

    books_by_day: dict[str, list[tuple[int, Path]]] = {}
    for path in book_root.iterdir() if book_root.exists() else ():
        match = book_pattern.fullmatch(path.name)
        if match:
            books_by_day.setdefault(match.group("day"), []).append(
                (int(match.group("depth")), path)
            )

    selected_trades: list[Path] = []
    selected_books: list[Path] = []
    missing: list[str] = []
    day = start
    while day <= end:
        key = day.isoformat()
        trade_path = trade_by_day.get(key)
        candidates = books_by_day.get(key, [])
        if book_depth != "auto":
            candidates = [item for item in candidates if item[0] == int(book_depth)]
        if trade_path is None or not candidates:
            missing.append(
                f"{key} (trade={'missing' if trade_path is None else 'ok'}, "
                f"book={'missing' if not candidates else 'ok'})"
            )
        else:
            selected_trades.append(trade_path)
            selected_books.append(max(candidates, key=lambda item: item[0])[1])
        day += timedelta(days=1)
    if missing:
        raise ValueError("incomplete archive coverage: " + "; ".join(missing))
    return selected_trades, selected_books

def build_bybit_microstructure_dataset(
    trade_archives: Sequence[str | Path],
    book_archives: Sequence[str | Path],
    *,
    output_dir: str | Path = "data/processed/bybit",
    bar_seconds: int = 1,
    book_sample_ms: int = 1000,
    depth_levels: int = 100,
    tolerance_ms: int = 1000,
) -> dict:
    """Combine paired consecutive daily archives into one causal H25 panel."""
    trade_paths = [Path(path) for path in trade_archives]
    book_paths = [Path(path) for path in book_archives]
    if not trade_paths or len(trade_paths) != len(book_paths):
        raise ValueError("provide the same non-zero number of trade and book archives")
    if bar_seconds < 1 or book_sample_ms < 1 or depth_levels < 100 or tolerance_ms < 0:
        raise ValueError(
            "bar_seconds and book_sample_ms must be positive, depth_levels at least 100, "
            "and tolerance_ms non-negative"
        )

    daily_trades: list[pd.DataFrame] = []
    daily_books: list[pd.DataFrame] = []
    daily_shells: list[pd.DataFrame] = []
    daily_reports: list[dict] = []
    dates: list[date] = []
    symbol: str | None = None

    pairs = sorted(zip(trade_paths, book_paths), key=lambda pair: pair[0].name)
    for trade_path, book_path in pairs:
        trades = load_bybit_trade_archive(
            trade_path, expected_symbol=symbol
        )
        trade_day = _single_utc_day(trades["timestamp_us"], unit="us")
        trade_symbols = set(trades["symbol"].dropna().astype(str))
        if len(trade_symbols) != 1:
            raise ValueError("each trade archive must contain exactly one symbol")
        archive_symbol = next(iter(trade_symbols))
        if symbol is None:
            symbol = archive_symbol
        elif archive_symbol != symbol:
            raise ValueError("all daily trade archives must use the same symbol")

        book, book_report = load_bybit_orderbook_archive(
            book_path,
            depth_levels=depth_levels,
            sample_every_ms=book_sample_ms,
        )
        if book.empty:
            raise ValueError(f"order-book archive contains no samples: {book_path}")
        if str(book_report.get("symbol")) != symbol:
            raise ValueError("trade and order-book archives must use the same symbol")
        book_day = _single_utc_day(
            pd.Series([
                book_report.get("data_timestamp_min_ms"),
                book_report.get("data_timestamp_max_ms"),
            ]),
            unit="ms",
        )
        if book_day != trade_day:
            raise ValueError(
                f"trade/book UTC date mismatch: {trade_day} versus {book_day}"
            )

        dates.append(trade_day)
        daily_trades.append(trades)
        daily_books.append(book)
        daily_shells.append(
            build_h25_depth_shell_features(book).rename(
                columns={"decision_timestamp_ms": "book_timestamp_ms"}
            )
        )
        daily_reports.append({
            "date": trade_day.isoformat(),
            "trade_archive": trade_path.name,
            "trade_archive_sha256": _sha256(trade_path),
            "trade_rows": len(trades),
            "book_archive": book_path.name,
            "book_archive_sha256": _sha256(book_path),
            "book_replay": book_report,
        })

    ordered_dates = _validate_consecutive_dates(dates)
    trades = pd.concat(daily_trades, ignore_index=True).sort_values(
        ["timestamp_us", "archive_row"], kind="mergesort"
    ).reset_index(drop=True)
    if trades["trade_id"].duplicated().any():
        raise ValueError("trade match IDs must be unique across daily archives")

    trade_bars = aggregate_bybit_trade_bars(trades, bar_seconds=bar_seconds)
    regular_trade_bars = regularize_bybit_trade_bars(
        trade_bars, bar_seconds=bar_seconds
    )
    book_features = pd.concat(daily_books, ignore_index=True).sort_values(
        "alignment_timestamp_ms", kind="mergesort"
    ).reset_index(drop=True)
    shell_features = pd.concat(daily_shells, ignore_index=True).sort_values(
        "book_timestamp_ms", kind="mergesort"
    ).reset_index(drop=True)

    shell_columns = [
        column for column in shell_features
        if column.startswith("depth_shell_") and column.endswith("_imbalance")
    ]
    # The raw replay also carries shell imbalances. Drop those copies so the
    # validated feature-builder output is joined without suffix collisions.
    book_for_join = book_features.drop(columns=shell_columns, errors="ignore")
    joined = merge_bybit_trade_bars_with_book(
        regular_trade_bars,
        book_for_join,
        tolerance_ms=tolerance_ms,
    )
    if joined.empty:
        raise ValueError("no trade bars could be joined to the order-book samples")
    joined = joined.merge(
        shell_features[["symbol", "book_timestamp_ms", *shell_columns]],
        on=["symbol", "book_timestamp_ms"],
        how="left",
        validate="many_to_one",
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / f"{symbol}_{bar_seconds}s_microstructure.parquet"
    joined.to_parquet(output_path, index=False)

    valid = joined["book_valid"].astype(bool)
    ages = joined.loc[valid, "book_age_ms"].dropna()
    report = {
        "status": "completed",
        "symbol": symbol,
        "start_date_utc": ordered_dates[0].isoformat(),
        "end_date_utc": ordered_dates[-1].isoformat(),
        "archive_days": [day.isoformat() for day in ordered_dates],
        "bar_seconds": bar_seconds,
        "book_sample_ms": book_sample_ms,
        "depth_levels": depth_levels,
        "join_tolerance_ms": tolerance_ms,
        "trade_rows": len(trades),
        "trade_bar_rows": len(trade_bars),
        "regularized_trade_bar_rows": len(regular_trade_bars),
        "seconds_without_prints": int(
            (~regular_trade_bars["trade_bar_observed"]).sum()
        ),
        "book_sample_rows": len(book_features),
        "valid_book_sample_rows": int(book_features["book_valid"].sum()),
        "joined_rows": len(joined),
        "rows_with_valid_book": int(valid.sum()),
        "rows_without_valid_book": int((~valid).sum()),
        "median_book_age_ms": float(ages.median()) if not ages.empty else None,
        "maximum_book_age_ms": float(ages.max()) if not ages.empty else None,
        "daily_sources": daily_reports,
        "measurement_boundary": (
            "Same-venue Bybit linear/inverse trade prints joined to sampled "
            "aggregate L2 price-level depth. No L3 queue position, hidden "
            "liquidity, participant identity or execution simulation is provided."
        ),
        "output_path": str(output_path),
    }
    report_path = output_path.with_suffix(".report.json")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return report

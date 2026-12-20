"""Bybit linear/inverse public trade archive ingestion and bar aggregation."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import requests


BYBIT_TRADING_BASE_URL = "https://public.bybit.com/trading"
_REQUIRED_COLUMNS = {
    "timestamp", "symbol", "side", "size", "price", "trdMatchID",
}
_OPTIONAL_NUMERIC_COLUMNS = (
    "grossValue", "homeNotional", "foreignNotional", "RPI",
)
_OPTIONAL_TEXT_COLUMNS = ("tickDirection",)
_DUPLICATE_CHECK_COLUMNS = (
    "timestamp_us", "symbol", "side", "size", "price", "trade_id",
    "grossValue", "homeNotional", "foreignNotional", "RPI",
)


class _DirectoryLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.links.append(href)


def parse_bybit_trade_listing(
    html: str,
    symbol: str,
    *,
    market: str = "linear",
) -> dict[str, str]:
    """Parse daily futures trade archive filenames from the Bybit listing."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("symbol must be uppercase alphanumeric or hyphenated")
    if market not in {"linear", "inverse"}:
        raise ValueError("market must be linear or inverse")
    parser = _DirectoryLinks()
    parser.feed(html)
    result: dict[str, str] = {}
    pattern = re.compile(
        rf"^{re.escape(symbol)}(?P<date>\d{{4}}-\d{{2}}-\d{{2}})\.csv\.gz$"
    )
    for link in parser.links:
        filename = link.rsplit("/", 1)[-1]
        match = pattern.fullmatch(filename)
        if match:
            result[match.group("date")] = filename
    return result


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_gzip(path: str | Path) -> None:
    try:
        with gzip.open(path, "rb") as handle:
            for _ in iter(lambda: handle.read(1024 * 1024), b""):
                pass
    except (OSError, EOFError) as exc:
        raise ValueError(f"invalid or truncated Bybit gzip archive: {path}") from exc


def download_bybit_trade_archives(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    market: str = "linear",
    output_dir: str | Path = "data/raw/bybit_trades",
    timeout: int = 120,
    retries: int = 3,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Download Bybit linear/inverse daily trade archives with SHA-256 manifests."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("symbol must be uppercase alphanumeric or hyphenated")
    if market not in {"linear", "inverse"}:
        raise ValueError("market must be linear or inverse")
    if timeout <= 0 or retries < 1:
        raise ValueError("timeout and retries must be positive")
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError("start_date must not be after end_date")

    client = session or requests.Session()
    directory_url = f"{BYBIT_TRADING_BASE_URL}/{symbol}/"
    listing_response = client.get(directory_url, timeout=30)
    listing_response.raise_for_status()
    listing = parse_bybit_trade_listing(
        listing_response.text, symbol, market=market
    )

    destination = Path(output_dir) / market / symbol
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, list):
            raise ValueError("existing trade manifest must contain a JSON list")
    else:
        manifest = []
    by_filename = {
        row["filename"]: row for row in manifest if "filename" in row
    }

    results: list[dict[str, Any]] = []
    day = start
    while day <= end:
        day_text = day.isoformat()
        filename = listing.get(day_text)
        if filename is None:
            results.append({
                "date": day_text, "symbol": symbol, "market": market,
                "status": "not_found",
            })
            day += timedelta(days=1)
            continue

        target = destination / filename
        if target.exists():
            try:
                _verify_gzip(target)
                result = {
                    "date": day_text, "symbol": symbol, "market": market,
                    "filename": filename, "path": str(target),
                    "bytes": target.stat().st_size,
                    "sha256": _sha256_file(target), "status": "skipped_existing",
                }
                results.append(result)
                by_filename[filename] = result
                manifest = sorted(
                    by_filename.values(), key=lambda row: row["filename"]
                )
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                day += timedelta(days=1)
                continue
            except (OSError, ValueError):
                target.unlink(missing_ok=True)

        url = f"{directory_url}{filename}"
        temporary = target.with_suffix(target.suffix + ".part")
        last_error: str | None = None
        for attempt in range(retries):
            digest = hashlib.sha256()
            byte_count = 0
            response = None
            try:
                response = client.get(url, stream=True, timeout=timeout)
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            digest.update(chunk)
                            byte_count += len(chunk)
                _verify_gzip(temporary)
                os.replace(temporary, target)
                last_error = None
                break
            except (requests.RequestException, OSError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                temporary.unlink(missing_ok=True)
                if attempt + 1 < retries:
                    time.sleep(min(2 ** attempt, 8))
            finally:
                if response is not None and hasattr(response, "close"):
                    response.close()
        if last_error is None:
            result = {
                "date": day_text, "symbol": symbol, "market": market,
                "filename": filename, "url": url, "path": str(target),
                "bytes": byte_count, "sha256": digest.hexdigest(),
                "status": "downloaded",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        else:
            result = {
                "date": day_text, "symbol": symbol, "market": market,
                "filename": filename, "url": url,
                "status": "failed", "error": last_error,
            }
        results.append(result)
        by_filename[filename] = result
        manifest = sorted(by_filename.values(), key=lambda row: row["filename"])
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        day += timedelta(days=1)

    run_manifest = {
        "provider": "Bybit public trading history archive",
        "symbol": symbol,
        "market": market,
        "start_date_inclusive": start.isoformat(),
        "end_date_inclusive": end.isoformat(),
        "results": results,
    }
    (destination / "download_run.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


def _normalise_trade_chunk(
    chunk: pd.DataFrame,
    *,
    expected_symbol: str | None,
    row_offset: int,
) -> pd.DataFrame:
    missing = _REQUIRED_COLUMNS.difference(chunk.columns)
    if missing:
        raise ValueError(f"trade archive missing columns: {sorted(missing)}")
    data = chunk.copy()
    for column in _OPTIONAL_NUMERIC_COLUMNS + _OPTIONAL_TEXT_COLUMNS:
        if column not in data:
            data[column] = pd.NA

    raw_timestamp = pd.to_numeric(data["timestamp"], errors="coerce")
    if raw_timestamp.isna().any() or not np.isfinite(raw_timestamp.to_numpy()).all():
        raise ValueError("trade timestamps must be finite Unix seconds")
    timestamp_us_float = np.rint(raw_timestamp.to_numpy(dtype=float) * 1_000_000)
    if (
        (timestamp_us_float < 0).any()
        or (timestamp_us_float > np.iinfo(np.int64).max).any()
    ):
        raise ValueError("trade timestamps are outside supported microsecond range")
    data["timestamp_seconds"] = raw_timestamp.astype(float)
    data["timestamp_us"] = timestamp_us_float.astype(np.int64)
    data["timestamp_ms"] = data["timestamp_us"] // 1_000

    if data["symbol"].isna().any():
        raise ValueError("trade symbol must be present")
    symbols = data["symbol"].astype(str).str.upper()
    if symbols.nunique() != 1:
        raise ValueError("one Bybit trade archive must contain exactly one symbol")
    symbol = symbols.iloc[0]
    if expected_symbol is not None and symbol != expected_symbol.upper():
        raise ValueError(
            f"trade archive symbol mismatch: expected {expected_symbol}, found {symbol}"
        )
    data["symbol"] = symbols

    sides = data["side"].astype(str).str.strip().str.lower()
    if not sides.isin({"buy", "sell"}).all():
        raise ValueError("Bybit trade side must be Buy or Sell")
    data["side"] = sides.map({"buy": "Buy", "sell": "Sell"})
    data["aggressor_sign"] = sides.map({"buy": 1, "sell": -1}).astype("int8")

    for column in ("size", "price"):
        data[column] = pd.to_numeric(data[column], errors="coerce").astype(float)
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"trade {column} values must be finite and positive")

    if data["trdMatchID"].isna().any():
        raise ValueError("trade match IDs must be present")
    data["trade_id"] = data["trdMatchID"].astype(str).str.strip()
    if data["trade_id"].eq("").any():
        raise ValueError("trade match IDs must be present")
    data["archive_row"] = np.arange(row_offset, row_offset + len(data), dtype=np.int64)

    for column in ("grossValue", "homeNotional", "foreignNotional"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        finite = data[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(finite).all():
            raise ValueError(f"{column} must be finite when present")

    rpi = pd.to_numeric(data["RPI"], errors="coerce")
    if not rpi.dropna().isin([0, 1]).all():
        raise ValueError("RPI must be 0, 1 or missing")
    data["RPI"] = rpi.astype("Int64")
    data["is_rpi"] = data["RPI"].eq(1).fillna(False).astype(bool)
    data["signed_size"] = data["aggressor_sign"] * data["size"]
    data["signed_gross_value"] = data["aggressor_sign"] * data["grossValue"]
    data["signed_home_notional"] = data["aggressor_sign"] * data["homeNotional"]
    data["signed_foreign_notional"] = data["aggressor_sign"] * data["foreignNotional"]

    return data


def load_bybit_trade_archive(
    path: str | Path,
    *,
    expected_symbol: str | None = None,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """Load a futures CSV.GZ archive and normalize timestamps to microseconds.

    The public linear/inverse archive timestamp is Unix seconds with a
    fractional component. Sorting is stable so original file order is
    preserved for ties, including historical files with second-only stamps.
    Duplicate trade IDs are removed only when their trade fields agree.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    _verify_gzip(path)
    chunks: list[pd.DataFrame] = []
    offset = 0
    try:
        for chunk in pd.read_csv(path, compression="gzip", chunksize=chunksize):
            normalized = _normalise_trade_chunk(
                chunk,
                expected_symbol=expected_symbol,
                row_offset=offset,
            )
            chunks.append(normalized)
            offset += len(normalized)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"could not parse Bybit trade CSV archive: {path}") from exc
    if not chunks:
        raise ValueError("Bybit trade archive contains no trade rows")

    trades = pd.concat(chunks, ignore_index=True)
    duplicate_mask = trades["trade_id"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicate_rows = trades.loc[duplicate_mask]
        for _, group in duplicate_rows.groupby("trade_id", sort=False):
            for column in _DUPLICATE_CHECK_COLUMNS:
                if group[column].nunique(dropna=False) > 1:
                    raise ValueError(
                        "conflicting rows share a Bybit trade match ID"
                    )
        trades = trades.drop_duplicates("trade_id", keep="first")

    trades = trades.sort_values(
        ["timestamp_us", "archive_row"], kind="mergesort"
    ).reset_index(drop=True)
    trades["timestamp_utc"] = pd.to_datetime(
        trades["timestamp_us"], unit="us", utc=True
    )
    return trades


def aggregate_bybit_trade_bars(
    trades: pd.DataFrame,
    *,
    bar_seconds: int = 1,
) -> pd.DataFrame:
    """Aggregate normalized Bybit prints into causal UTC bars.

    Size and notional columns retain the native units in the archive. This is
    important because inverse-contract size is not interchangeable with
    linear base-coin size.
    """
    if bar_seconds < 1:
        raise ValueError("bar_seconds must be positive")
    required = {
        "timestamp_ms", "timestamp_us", "symbol", "side", "price",
        "size", "signed_size", "aggressor_sign", "trade_id", "grossValue",
        "signed_gross_value", "homeNotional", "signed_home_notional",
        "foreignNotional", "signed_foreign_notional", "RPI", "is_rpi",
        "archive_row",
    }
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"normalized trades missing columns: {sorted(missing)}")
    if trades.empty:
        return pd.DataFrame()
    data = trades.sort_values(
        ["timestamp_us", "archive_row"], kind="mergesort"
    ).copy()
    bar_ms = bar_seconds * 1000
    data["bar_timestamp_ms"] = (data["timestamp_ms"] // bar_ms) * bar_ms
    data["buy_size"] = data["size"].where(data["aggressor_sign"] > 0, 0.0)
    data["sell_size"] = data["size"].where(data["aggressor_sign"] < 0, 0.0)
    data["buy_trade"] = (data["aggressor_sign"] > 0).astype("int8")
    data["sell_trade"] = (data["aggressor_sign"] < 0).astype("int8")
    data["rpi_trade"] = data["is_rpi"].astype("int8")
    data["known_non_rpi_trade"] = (
        data["RPI"].eq(0).fillna(False).astype("int8")
    )
    data["unknown_rpi_trade"] = data["RPI"].isna().astype("int8")
    rpi_mask = data["RPI"].eq(1).fillna(False)
    non_rpi_mask = data["RPI"].eq(0).fillna(False)
    unknown_rpi_mask = data["RPI"].isna()
    data["rpi_signed_size"] = data["signed_size"].where(rpi_mask, 0.0)
    data["non_rpi_signed_size"] = data["signed_size"].where(non_rpi_mask, 0.0)
    data["unknown_rpi_signed_size"] = data["signed_size"].where(
        unknown_rpi_mask, 0.0
    )

    grouped = data.groupby("bar_timestamp_ms", sort=True)
    bars = grouped.agg(
        symbol=("symbol", "first"),
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        signed_volume=("signed_size", "sum"),
        buy_volume=("buy_size", "sum"),
        sell_volume=("sell_size", "sum"),
        trade_count=("trade_id", "size"),
        buy_trade_count=("buy_trade", "sum"),
        sell_trade_count=("sell_trade", "sum"),
        signed_trade_count=("aggressor_sign", "sum"),
        gross_value=("grossValue", "sum"),
        signed_gross_value=("signed_gross_value", "sum"),
        home_notional=("homeNotional", "sum"),
        signed_home_notional=("signed_home_notional", "sum"),
        foreign_notional=("foreignNotional", "sum"),
        signed_foreign_notional=("signed_foreign_notional", "sum"),
        rpi_trade_count=("rpi_trade", "sum"),
        known_non_rpi_trade_count=("known_non_rpi_trade", "sum"),
        unknown_rpi_trade_count=("unknown_rpi_trade", "sum"),
        rpi_signed_volume=("rpi_signed_size", "sum"),
        non_rpi_signed_volume=("non_rpi_signed_size", "sum"),
        unknown_rpi_signed_volume=("unknown_rpi_signed_size", "sum"),
    ).reset_index()
    bars = bars.rename(columns={"bar_timestamp_ms": "timestamp_ms"})
    bars["bar_end_timestamp_ms"] = bars["timestamp_ms"] + bar_ms
    bars["timestamp_utc"] = pd.to_datetime(
        bars["timestamp_ms"], unit="ms", utc=True
    )
    bars["bar_end_timestamp_utc"] = pd.to_datetime(
        bars["bar_end_timestamp_ms"], unit="ms", utc=True
    )
    bars["bar_seconds"] = bar_seconds
    return bars


def regularize_bybit_trade_bars(
    trade_bars: pd.DataFrame,
    *,
    bar_seconds: int = 1,
) -> pd.DataFrame:
    """Create a complete regular bar-end grid, zero-filling empty trade bars.

    OHLC remains missing for empty intervals. Flow, count and notional fields
    are zero because no prints were observed in those intervals. The output
    preserves both interval start and decision-time end timestamps.
    """
    if bar_seconds < 1:
        raise ValueError("bar_seconds must be positive")
    if trade_bars.empty:
        return pd.DataFrame()
    required = {
        "timestamp_ms", "bar_end_timestamp_ms", "symbol", "trade_count", "bar_seconds"
    }
    if missing := required.difference(trade_bars.columns):
        raise ValueError(f"trade bars missing columns: {sorted(missing)}")
    symbols = set(trade_bars["symbol"].dropna().astype(str))
    if len(symbols) != 1:
        raise ValueError("regularization requires exactly one symbol")
    if trade_bars["bar_end_timestamp_ms"].duplicated().any():
        raise ValueError("trade bars must have unique bar-end timestamps")
    bar_ms = bar_seconds * 1000
    if not (trade_bars["bar_seconds"] == bar_seconds).all():
        raise ValueError("trade bar interval does not match bar_seconds")
    start = int(trade_bars["bar_end_timestamp_ms"].min())
    end = int(trade_bars["bar_end_timestamp_ms"].max())
    if start % bar_ms or end % bar_ms:
        raise ValueError("bar-end timestamps must align to the requested interval")
    grid_end = np.arange(start, end + bar_ms, bar_ms, dtype=np.int64)
    grid = pd.DataFrame({
        "bar_end_timestamp_ms": grid_end,
        "timestamp_ms": grid_end - bar_ms,
        "symbol": next(iter(symbols)),
    })
    result = grid.merge(
        trade_bars,
        on=["bar_end_timestamp_ms", "timestamp_ms", "symbol"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_source"),
    )
    result["trade_bar_observed"] = result["trade_count"].notna()
    zero_columns = (
        "volume", "signed_volume", "buy_volume", "sell_volume",
        "trade_count", "buy_trade_count", "sell_trade_count",
        "signed_trade_count", "gross_value", "signed_gross_value",
        "home_notional", "signed_home_notional",
        "foreign_notional", "signed_foreign_notional",
        "rpi_trade_count", "known_non_rpi_trade_count",
        "unknown_rpi_trade_count", "rpi_signed_volume",
        "non_rpi_signed_volume", "unknown_rpi_signed_volume",
    )
    for column in zero_columns:
        if column in result:
            result[column] = result[column].fillna(0.0)
    result["timestamp_utc"] = pd.to_datetime(
        result["timestamp_ms"], unit="ms", utc=True
    )
    result["bar_end_timestamp_utc"] = pd.to_datetime(
        result["bar_end_timestamp_ms"], unit="ms", utc=True
    )
    result["bar_seconds"] = bar_seconds
    return result


def merge_bybit_trade_bars_with_book(
    trade_bars: pd.DataFrame,
    book_features: pd.DataFrame,
    *,
    tolerance_ms: int = 1000,
    trade_time_column: str | None = None,
) -> pd.DataFrame:
    """Causally attach the most recent Bybit L2 state to same-venue trade bars.

    By default, bars are joined at bar_end_timestamp_ms because bar flow is
    only known after the interval closes. Matching uses book alignment time
    (matching-engine time when available, otherwise message time) and a
    backward as-of join. Invalid book samples are retained so stale pre-gap
    depth cannot leak forward through an update gap.
    """
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be non-negative")
    if trade_bars.empty or book_features.empty:
        return pd.DataFrame()
    required_trades = {"timestamp_ms", "symbol"}
    if trade_time_column is None:
        trade_time_column = (
            "bar_end_timestamp_ms"
            if "bar_end_timestamp_ms" in trade_bars else "timestamp_ms"
        )
    if trade_time_column not in trade_bars:
        raise ValueError(f"trade bars missing decision time column {trade_time_column}")
    required_book = {"alignment_timestamp_ms", "symbol", "book_valid"}
    if missing := required_trades.difference(trade_bars.columns):
        raise ValueError(f"trade bars missing columns: {sorted(missing)}")
    if missing := required_book.difference(book_features.columns):
        raise ValueError(f"book features missing columns: {sorted(missing)}")
    trade_symbols = set(trade_bars["symbol"].dropna().astype(str))
    book_symbols = set(book_features["symbol"].dropna().astype(str))
    if len(trade_symbols) != 1 or trade_symbols != book_symbols:
        raise ValueError("trade bars and order book must contain the same single symbol")

    alignment_times = pd.to_numeric(
        book_features["alignment_timestamp_ms"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(alignment_times).all():
        raise ValueError("book alignment timestamps must be finite")
    if np.any(np.diff(alignment_times) < 0):
        raise ValueError("book alignment timestamps must be monotonic in replay order")
    if pd.Series(alignment_times).duplicated().any():
        raise ValueError("book alignment timestamps must be unique after sampling")

    left = trade_bars.sort_values(trade_time_column, kind="mergesort").copy()
    right = book_features.sort_values(
        "alignment_timestamp_ms", kind="mergesort"
    ).copy()
    right = right.rename(
        columns={"alignment_timestamp_ms": "book_timestamp_ms"}
    )
    merged = pd.merge_asof(
        left,
        right,
        left_on=trade_time_column,
        right_on="book_timestamp_ms",
        by="symbol",
        direction="backward",
        tolerance=tolerance_ms,
        suffixes=("_trade", "_book"),
    )
    merged["decision_timestamp_ms"] = merged[trade_time_column]
    merged["book_age_ms"] = (
        merged["decision_timestamp_ms"] - merged["book_timestamp_ms"]
    )
    merged["book_valid"] = merged["book_valid"].fillna(False).astype(bool)
    return merged

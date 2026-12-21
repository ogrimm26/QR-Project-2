"""Bybit historical L2 archive ingestion and fail-closed book replay."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
from collections.abc import Iterable
import zipfile

import numpy as np
import pandas as pd
import requests


BYBIT_ORDERBOOK_BASE_URL = "https://quote-saver.bycsi.com/orderbook"
_MARKET_PATHS = {"linear": "linear", "spot": "spot", "inverse": "inverse"}
_ARCHIVE_PATTERN = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<symbol>[A-Z0-9-]+)_ob(?P<depth>200|500)\.data\.zip$"
)
_DEPTH_BANDS = (1, 5, 10, 20)
_DEPTH_SHELLS = ((1, 1), (2, 5), (6, 10), (11, 50), (51, 100))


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


def parse_bybit_archive_listing(html: str, symbol: str) -> dict[str, list[dict[str, Any]]]:
    """Parse archive filenames from the official Bybit directory listing."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("symbol must be uppercase alphanumeric")
    parser = _DirectoryLinks()
    parser.feed(html)
    result: dict[str, list[dict[str, Any]]] = {}
    for link in parser.links:
        filename = link.rsplit("/", 1)[-1]
        match = _ARCHIVE_PATTERN.fullmatch(filename)
        if match is None or match.group("symbol") != symbol:
            continue
        day = match.group("date")
        result.setdefault(day, []).append({
            "filename": filename,
            "depth": int(match.group("depth")),
        })
    for entries in result.values():
        entries.sort(key=lambda item: item["depth"], reverse=True)
    return result


def _archive_member(path: str | Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                name for name in archive.namelist()
                if name.lower().endswith(".data") and not name.endswith("/")
            ]
            if len(members) != 1:
                raise ValueError(
                    f"expected exactly one .data member in archive, found {len(members)}"
                )
            return members[0]
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid Bybit order-book ZIP archive: {path}") from exc


def _verify_archive(path: str | Path) -> None:
    member = _archive_member(path)
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
    if bad_member is not None:
        raise ValueError(f"ZIP CRC verification failed for {bad_member}")
    if not member:
        raise ValueError("archive contains no usable .data member")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_bybit_orderbook_archives(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    market: str = "linear",
    depth: int | str = "auto",
    output_dir: str | Path = "data/raw/bybit_orderbook",
    timeout: int = 120,
    retries: int = 3,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Download a date range of Bybit public L2 archives with SHA-256 manifests.

    Date bounds are inclusive. depth='auto' chooses the deepest archive
    available for each date. Downloads are streamed to a temporary file,
    CRC-checked, and atomically renamed only after validation.
    """
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9-]+", symbol):
        raise ValueError("symbol must be uppercase alphanumeric")
    if market not in _MARKET_PATHS:
        raise ValueError(f"market must be one of {sorted(_MARKET_PATHS)}")
    if depth != "auto" and depth not in {200, 500, "200", "500"}:
        raise ValueError("depth must be 'auto', 200 or 500")
    if timeout <= 0 or retries < 1:
        raise ValueError("timeout and retries must be positive")
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError("start_date must not be after end_date")
    depth_value = None if depth == "auto" else int(depth)
    if market == "spot" and depth_value == 500:
        raise ValueError("Bybit spot archive depth is 200 levels")

    client = session or requests.Session()
    directory_url = f"{BYBIT_ORDERBOOK_BASE_URL}/{_MARKET_PATHS[market]}/{symbol}/"
    listing_response = client.get(directory_url, timeout=30)
    listing_response.raise_for_status()
    listing = parse_bybit_archive_listing(listing_response.text, symbol)

    destination = Path(output_dir) / market / symbol
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, list):
            raise ValueError("existing archive manifest must contain a JSON list")
    else:
        manifest = []
    by_filename = {row["filename"]: row for row in manifest if "filename" in row}

    results: list[dict[str, Any]] = []
    day = start
    while day <= end:
        day_text = day.isoformat()
        candidates = listing.get(day_text, [])
        if depth != "auto":
            candidates = [
                row for row in candidates if row["depth"] == int(depth)
            ]
        if not candidates:
            result = {
                "date": day_text, "symbol": symbol, "market": market,
                "status": "not_found",
            }
            results.append(result)
            day += timedelta(days=1)
            continue

        selected = candidates[0]
        filename = selected["filename"]
        target = destination / filename
        if target.exists():
            try:
                _verify_archive(target)
                result = {
                    "date": day_text, "symbol": symbol, "market": market,
                    "depth": selected["depth"], "filename": filename,
                    "path": str(target), "bytes": target.stat().st_size,
                    "sha256": _sha256_file(target), "status": "skipped_existing",
                }
                results.append(result)
                by_filename[filename] = result
                manifest = sorted(by_filename.values(), key=lambda row: row["filename"])
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                day += timedelta(days=1)
                continue
            except (OSError, ValueError, zipfile.BadZipFile):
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
                _verify_archive(temporary)
                os.replace(temporary, target)
                last_error = None
                break
            except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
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
                "depth": selected["depth"], "filename": filename,
                "url": url, "path": str(target), "bytes": byte_count,
                "sha256": digest.hexdigest(), "status": "downloaded",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        else:
            result = {
                "date": day_text, "symbol": symbol, "market": market,
                "depth": selected["depth"], "filename": filename,
                "url": url, "status": "failed", "error": last_error,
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
        "provider": "Bybit public historical order-book archive",
        "symbol": symbol,
        "market": market,
        "start_date_inclusive": start.isoformat(),
        "end_date_inclusive": end.isoformat(),
        "requested_depth": depth,
        "results": results,
    }
    (destination / "download_run.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


def iter_bybit_orderbook_archive(path: str | Path) -> Iterable[dict[str, Any]]:
    """Yield parsed JSONL events from a single-member Bybit .data.zip archive."""
    member = _archive_member(path)
    try:
        with zipfile.ZipFile(path) as archive, archive.open(member) as source:
            line_number = 0
            for raw_line in source:
                line_number += 1
                if not raw_line.strip():
                    continue
                try:
                    event = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSON on archive line {line_number}"
                    ) from exc
                if not isinstance(event, dict):
                    raise TypeError(f"archive line {line_number} is not a JSON object")
                yield event
    except zipfile.BadZipFile as exc:
        raise ValueError(f"invalid Bybit order-book ZIP archive: {path}") from exc


def _parse_levels(
    levels: Any, *, side: str, allow_deletes: bool
) -> list[tuple[float, float]]:
    if not isinstance(levels, list):
        raise TypeError(f"{side} levels must be a list")
    parsed: list[tuple[float, float]] = []
    seen: set[float] = set()
    for level in levels:
        if not isinstance(level, (list, tuple)) or len(level) != 2:
            raise ValueError(f"invalid {side} price level")
        try:
            price, quantity = float(level[0]), float(level[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-numeric {side} price level") from exc
        if not math.isfinite(price) or not math.isfinite(quantity) or price <= 0:
            raise ValueError(f"{side} price and quantity must be finite; price positive")
        if quantity < 0 or (quantity == 0 and not allow_deletes):
            raise ValueError(f"invalid {side} quantity")
        if price in seen:
            raise ValueError(f"duplicate {side} price level in one event")
        seen.add(price)
        parsed.append((price, quantity))
    return parsed


def _book_metrics(
    bids: dict[float, float],
    asks: dict[float, float],
    *,
    depth_levels: int,
) -> dict[str, Any]:
    bid_prices = sorted(bids, reverse=True)[:depth_levels]
    ask_prices = sorted(asks)[:depth_levels]
    best_bid, best_ask = bid_prices[0], ask_prices[0]
    bid_qty, ask_qty = bids[best_bid], asks[best_ask]
    mid = (best_bid + best_ask) / 2.0
    spread = best_ask - best_bid
    total_top = bid_qty + ask_qty
    microprice = (
        (best_ask * bid_qty + best_bid * ask_qty) / total_top
        if total_top > 0 else float("nan")
    )
    result: dict[str, Any] = {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid,
        "spread": spread,
        "spread_bps": spread / mid * 10_000.0,
        "best_bid_quantity": bid_qty,
        "best_ask_quantity": ask_qty,
        "microprice": microprice,
        "microprice_basis_points": (microprice - mid) / mid * 10_000.0,
        "bid_levels_observed": len(bids),
        "ask_levels_observed": len(asks),
    }
    for band in _DEPTH_BANDS:
        if band > depth_levels:
            continue
        bid_depth = sum(bids[price] for price in bid_prices[:band])
        ask_depth = sum(asks[price] for price in ask_prices[:band])
        total_depth = bid_depth + ask_depth
        result[f"bid_depth_{band}"] = bid_depth
        result[f"ask_depth_{band}"] = ask_depth
        result[f"depth_imbalance_{band}"] = (
            (bid_depth - ask_depth) / total_depth
            if total_depth > 0 else float("nan")
        )

    # Disjoint, price-weighted depth shells. A shell is emitted only when
    # both sides contain its full rank range; partial shells are not imputed.
    for lower, upper in _DEPTH_SHELLS:
        name = f"depth_shell_{lower}_{upper}"
        if upper > depth_levels:
            continue
        bid_shell = bid_prices[lower - 1:upper]
        ask_shell = ask_prices[lower - 1:upper]
        if len(bid_shell) != upper - lower + 1 or len(ask_shell) != upper - lower + 1:
            bid_notional = ask_notional = float("nan")
            imbalance = float("nan")
        else:
            bid_notional = sum(price * bids[price] for price in bid_shell)
            ask_notional = sum(price * asks[price] for price in ask_shell)
            total_notional = bid_notional + ask_notional
            imbalance = (
                (bid_notional - ask_notional) / total_notional
                if total_notional > 0 else float("nan")
            )
        result[f"{name}_bid_notional"] = bid_notional
        result[f"{name}_ask_notional"] = ask_notional
        result[f"{name}_imbalance"] = imbalance
    return result


def replay_bybit_orderbook(
    events: Iterable[dict[str, Any]],
    *,
    depth_levels: int = 20,
    sample_every_ms: int = 1000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay snapshot/delta events and sample valid L2 state.

    Update-ID gaps, timestamp regressions, invalid books and restart deltas
    invalidate the local book. Deltas are ignored until a new full snapshot
    arrives. Sequence IDs are checked for monotonicity but are not assumed to
    be consecutive. This is deliberately fail-closed.
    """
    if not 1 <= depth_levels <= 500:
        raise ValueError("depth_levels must be between 1 and 500")
    if sample_every_ms < 1:
        raise ValueError("sample_every_ms must be positive")

    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    valid = False
    symbol: str | None = None
    last_update_id: int | None = None
    last_sequence: int | None = None
    last_timestamp: int | None = None
    next_sample_timestamp: int | None = None
    events_in_window = 0
    rows: list[dict[str, Any]] = []
    counts = {
        "events": 0, "snapshots": 0, "deltas": 0, "resets": 0,
        "update_gaps": 0, "sequence_regressions": 0,
        "timestamp_regressions": 0, "duplicates": 0, "stale_events": 0,
        "orphan_deltas": 0, "invalid_books": 0, "sampled_rows": 0,
        "valid_sampled_rows": 0,
    }

    def invalidate() -> None:
        nonlocal valid, bids, asks, last_update_id, last_sequence
        valid = False
        bids = {}
        asks = {}
        last_update_id = None
        last_sequence = None

    def sample(timestamp: int, matching_timestamp: int | None) -> None:
        row: dict[str, Any] = {
            "timestamp_ms": timestamp,
            "matching_engine_timestamp_ms": matching_timestamp,
            "alignment_timestamp_ms": (
                matching_timestamp if matching_timestamp is not None else timestamp
            ),
            "alignment_clock": (
                "matching_engine" if matching_timestamp is not None else "message_fallback"
            ),
            "symbol": symbol,
            "book_valid": valid,
            "book_update_id": last_update_id,
            "book_sequence": last_sequence,
            "events_in_sample": events_in_window,
        }
        if valid:
            row.update(_book_metrics(bids, asks, depth_levels=depth_levels))
            counts["valid_sampled_rows"] += 1
        else:
            row.update({
                "best_bid": np.nan, "best_ask": np.nan, "mid_price": np.nan,
                "spread": np.nan, "spread_bps": np.nan,
                "best_bid_quantity": np.nan, "best_ask_quantity": np.nan,
                "microprice": np.nan, "microprice_basis_points": np.nan,
                "bid_levels_observed": 0, "ask_levels_observed": 0,
            })
            for band in _DEPTH_BANDS:
                if band <= depth_levels:
                    row[f"bid_depth_{band}"] = np.nan
                    row[f"ask_depth_{band}"] = np.nan
                    row[f"depth_imbalance_{band}"] = np.nan
            for lower, upper in _DEPTH_SHELLS:
                if upper <= depth_levels:
                    name = f"depth_shell_{lower}_{upper}"
                    row[f"{name}_bid_notional"] = np.nan
                    row[f"{name}_ask_notional"] = np.nan
                    row[f"{name}_imbalance"] = np.nan
        rows.append(row)
        counts["sampled_rows"] += 1

    for event in events:
        counts["events"] += 1
        if not isinstance(event, dict):
            raise TypeError("each order-book event must be a dictionary")
        event_type = event.get("type")
        data = event.get("data")
        if event_type not in {"snapshot", "delta"} or not isinstance(data, dict):
            counts["invalid_books"] += 1
            invalidate()
            continue
        try:
            timestamp = int(event["ts"])
            update_id = int(data["u"])
            sequence = int(data["seq"])
            event_symbol = data["s"]
            matching_timestamp = (
                int(event["cts"]) if event.get("cts") is not None else None
            )
        except (KeyError, TypeError, ValueError):
            counts["invalid_books"] += 1
            invalidate()
            continue
        if (
            timestamp < 0 or update_id < 0 or sequence < 0
            or not isinstance(event_symbol, str) or not event_symbol
        ):
            counts["invalid_books"] += 1
            invalidate()
            continue
        if symbol is None:
            symbol = event_symbol
        elif symbol != event_symbol:
            raise ValueError("one replay stream must contain exactly one symbol")
        if last_timestamp is not None and timestamp < last_timestamp:
            counts["timestamp_regressions"] += 1
            invalidate()
            last_timestamp = timestamp
            continue
        last_timestamp = timestamp
        events_in_window += 1
        if next_sample_timestamp is None:
            next_sample_timestamp = timestamp

        if event_type == "snapshot":
            counts["snapshots"] += 1
            try:
                new_bids = dict(_parse_levels(
                    data.get("b", []), side="bid", allow_deletes=False
                ))
                new_asks = dict(_parse_levels(
                    data.get("a", []), side="ask", allow_deletes=False
                ))
                if not new_bids or not new_asks:
                    raise ValueError("snapshot must contain both sides")
                if max(new_bids) >= min(new_asks):
                    raise ValueError("snapshot is crossed or locked")
            except ValueError:
                counts["invalid_books"] += 1
                invalidate()
            else:
                if last_update_id is not None:
                    counts["resets"] += 1
                bids, asks = new_bids, new_asks
                valid = True
                last_update_id = update_id
                last_sequence = sequence
        else:
            counts["deltas"] += 1
            if update_id == 1:
                counts["resets"] += 1
                invalidate()
            elif not valid or last_update_id is None:
                counts["orphan_deltas"] += 1
            elif update_id == last_update_id:
                counts["duplicates"] += 1
            elif update_id < last_update_id:
                counts["stale_events"] += 1
            elif update_id != last_update_id + 1:
                counts["update_gaps"] += 1
                invalidate()
            elif last_sequence is not None and sequence < last_sequence:
                counts["sequence_regressions"] += 1
                invalidate()
            else:
                try:
                    bid_changes = _parse_levels(
                        data.get("b", []), side="bid", allow_deletes=True
                    )
                    ask_changes = _parse_levels(
                        data.get("a", []), side="ask", allow_deletes=True
                    )
                    for price, quantity in bid_changes:
                        if quantity == 0:
                            bids.pop(price, None)
                        else:
                            bids[price] = quantity
                    for price, quantity in ask_changes:
                        if quantity == 0:
                            asks.pop(price, None)
                        else:
                            asks[price] = quantity
                    if not bids or not asks or max(bids) >= min(asks):
                        raise ValueError("delta produced an invalid or crossed book")
                except ValueError:
                    counts["invalid_books"] += 1
                    invalidate()
                else:
                    last_update_id = update_id
                    last_sequence = sequence

        if next_sample_timestamp is not None and timestamp >= next_sample_timestamp:
            sample(timestamp, matching_timestamp)
            events_in_window = 0
            next_sample_timestamp = timestamp + sample_every_ms

    frame = pd.DataFrame(rows)
    report = {
        "status": "completed" if counts["valid_sampled_rows"] else "no_valid_book",
        "symbol": symbol,
        "depth_levels": depth_levels,
        "sample_every_ms": sample_every_ms,
        **counts,
        "data_timestamp_min_ms": (
            int(frame["timestamp_ms"].min()) if not frame.empty else None
        ),
        "data_timestamp_max_ms": (
            int(frame["timestamp_ms"].max()) if not frame.empty else None
        ),
        "measurement_boundary": (
            "L2 aggregate price-level depth only; no individual order IDs, "
            "queue position, hidden liquidity or participant identity."
        ),
    }
    return frame, report


def load_bybit_orderbook_archive(
    path: str | Path,
    *,
    depth_levels: int = 20,
    sample_every_ms: int = 1000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream a Bybit .data.zip archive through the snapshot/delta replayer."""
    return replay_bybit_orderbook(
        iter_bybit_orderbook_archive(path),
        depth_levels=depth_levels,
        sample_every_ms=sample_every_ms,
    )

"""Build a same-venue Bybit trade/L2 feature panel for research."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from alphaforge.bybit_orderbook import load_bybit_orderbook_archive
from alphaforge.h25_depth_shells import build_h25_depth_shell_features
from alphaforge.bybit_trades import (
    aggregate_bybit_trade_bars,
    load_bybit_trade_archive,
    merge_bybit_trade_bars_with_book,
    regularize_bybit_trade_bars,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay same-venue Bybit trades and L2 book into a Parquet panel."
    )
    parser.add_argument("--trade-archive", required=True)
    parser.add_argument("--book-archive", required=True)
    parser.add_argument("--bar-seconds", type=int, default=1)
    parser.add_argument("--book-sample-ms", type=int, default=1000)
    parser.add_argument(
        "--depth-levels", type=int, default=100,
        help="L2 levels to replay; use at least 100 for the complete H25 shell set",
    )
    parser.add_argument("--tolerance-ms", type=int, default=1000)
    parser.add_argument("--output-dir", default="data/processed/bybit")
    args = parser.parse_args()

    trade_path = Path(args.trade_archive)
    book_path = Path(args.book_archive)
    trades = load_bybit_trade_archive(trade_path)
    symbol = str(trades["symbol"].iloc[0])
    trade_bars = aggregate_bybit_trade_bars(
        trades, bar_seconds=args.bar_seconds
    )
    regular_trade_bars = regularize_bybit_trade_bars(
        trade_bars, bar_seconds=args.bar_seconds
    )
    book_features, book_report = load_bybit_orderbook_archive(
        book_path,
        depth_levels=args.depth_levels,
        sample_every_ms=args.book_sample_ms,
    )
    if book_report.get("symbol") != symbol:
        raise ValueError(
            f"trade/book symbol mismatch: {symbol} vs {book_report.get('symbol')}"
        )
    shell_columns = [
        column for column in shell_features
        if column.startswith("depth_shell_") and column.endswith("_imbalance")
    ]
    # Replace replay-provided shell imbalance columns with the validated
    # feature-builder output; retaining both would create suffixed columns.
    book_for_join = book_features.drop(columns=shell_columns, errors="ignore")
    joined = merge_bybit_trade_bars_with_book(
        regular_trade_bars,
        book_for_join,
        tolerance_ms=args.tolerance_ms,
    )
    if joined.empty:
        raise ValueError("no trade bars could be joined to the order-book samples")

    # Attach disjoint shell measurements to the exact book sample selected by
    # the causal backward as-of join. Do not independently as-of join them.
    shell_features = build_h25_depth_shell_features(book_features).rename(
        columns={"decision_timestamp_ms": "book_timestamp_ms"}
    )
    joined = joined.merge(
        shell_features[["symbol", "book_timestamp_ms", *shell_columns]],
        on=["symbol", "book_timestamp_ms"],
        how="left",
        validate="many_to_one",
    )

    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / f"{symbol}_{args.bar_seconds}s_microstructure.parquet"
    joined.to_parquet(output_path, index=False)

    matched = joined["book_valid"].astype(bool)
    ages = joined.loc[matched, "book_age_ms"].dropna()
    report = {
        "status": "completed",
        "symbol": symbol,
        "bar_seconds": args.bar_seconds,
        "book_sample_ms": args.book_sample_ms,
        "depth_levels": args.depth_levels,
        "join_tolerance_ms": args.tolerance_ms,
        "trade_archive": str(trade_path),
        "trade_archive_sha256": _sha256(trade_path),
        "book_archive": str(book_path),
        "book_archive_sha256": _sha256(book_path),
        "trade_rows": len(trades),
        "trade_bar_rows": len(trade_bars),
        "regularized_trade_bar_rows": len(regular_trade_bars),
        "seconds_without_prints": int((~regular_trade_bars["trade_bar_observed"]).sum()),
        "book_sample_rows": len(book_features),
        "valid_book_sample_rows": int(book_features["book_valid"].sum()),
        "joined_rows": len(joined),
        "rows_with_valid_book": int(matched.sum()),
        "rows_without_valid_book": int((~matched).sum()),
        "median_book_age_ms": float(ages.median()) if not ages.empty else None,
        "maximum_book_age_ms": float(ages.max()) if not ages.empty else None,
        "book_replay": book_report,
        "measurement_boundary": (
            "Same-venue linear/inverse trade prints joined to sampled aggregate "
            "L2 price-level depth. No L3 queue position, hidden liquidity, "
            "participant identity or execution simulation is provided."
        ),
        "output_path": str(output_path),
    }
    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

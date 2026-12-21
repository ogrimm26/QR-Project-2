"""Build a continuous Bybit panel by discovering daily archives in directories."""
from __future__ import annotations

import argparse

from alphaforge.bybit_dataset import (
    build_bybit_microstructure_dataset,
    discover_bybit_archive_pairs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Discover exact daily Bybit trade/L2 archive pairs and build "
            "a continuous same-venue microstructure panel."
        )
    )
    parser.add_argument("--trade-dir", required=True)
    parser.add_argument("--book-dir", required=True)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD, inclusive UTC")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD, inclusive UTC")
    parser.add_argument("--book-depth", choices=("auto", "200", "500"), default="auto")
    parser.add_argument("--output-dir", default="data/processed/bybit")
    parser.add_argument("--bar-seconds", type=int, default=1)
    parser.add_argument("--book-sample-ms", type=int, default=1000)
    parser.add_argument("--depth-levels", type=int, default=100)
    parser.add_argument("--tolerance-ms", type=int, default=1000)
    args = parser.parse_args()

    trades, books = discover_bybit_archive_pairs(
        args.trade_dir,
        args.book_dir,
        symbol=args.symbol.upper(),
        start_date=args.start_date,
        end_date=args.end_date,
        book_depth=args.book_depth,
    )
    report = build_bybit_microstructure_dataset(
        trades,
        books,
        output_dir=args.output_dir,
        bar_seconds=args.bar_seconds,
        book_sample_ms=args.book_sample_ms,
        depth_levels=args.depth_levels,
        tolerance_ms=args.tolerance_ms,
    )
    print(
        f"Built {report['joined_rows']:,} rows for {report['symbol']} "
        f"across {len(report['archive_days'])} UTC days; "
        f"{report['rows_with_valid_book']:,} rows have valid book data."
    )
    print(f"Panel: {report['output_path']}")


if __name__ == "__main__":
    main()

"""Build a continuous Bybit microstructure panel from daily archive pairs."""
from __future__ import annotations

import argparse

from alphaforge.bybit_dataset import build_bybit_microstructure_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine consecutive same-venue Bybit trade and L2 archive days."
    )
    parser.add_argument(
        "--trade-archive", action="append", required=True,
        help="Daily trade CSV.GZ archive; repeat once per UTC date.",
    )
    parser.add_argument(
        "--book-archive", action="append", required=True,
        help="Matching daily order-book ZIP archive; repeat in the same date order.",
    )
    parser.add_argument("--output-dir", default="data/processed/bybit")
    parser.add_argument("--bar-seconds", type=int, default=1)
    parser.add_argument("--book-sample-ms", type=int, default=1000)
    parser.add_argument("--depth-levels", type=int, default=100)
    parser.add_argument("--tolerance-ms", type=int, default=1000)
    args = parser.parse_args()

    report = build_bybit_microstructure_dataset(
        args.trade_archive,
        args.book_archive,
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

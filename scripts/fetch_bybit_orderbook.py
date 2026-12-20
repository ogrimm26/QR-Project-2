"""Download Bybit historical L2 order-book archives with provenance manifests."""
from __future__ import annotations

import argparse

from alphaforge.bybit_orderbook import download_bybit_orderbook_archives


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Bybit public order-book snapshot/delta archives."
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market", choices=("linear", "spot", "inverse"), default="linear")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--depth", choices=("auto", "200", "500"), default="auto")
    parser.add_argument("--output-dir", default="data/raw/bybit_orderbook")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    depth: int | str = args.depth if args.depth == "auto" else int(args.depth)
    results = download_bybit_orderbook_archives(
        args.symbol.upper(),
        args.start_date,
        args.end_date,
        market=args.market,
        depth=depth,
        output_dir=args.output_dir,
        timeout=args.timeout,
        retries=args.retries,
    )
    for result in results:
        print(
            f"{result['date']} {result.get('filename', '')}: "
            f"{result['status']}"
        )
    downloaded = sum(result["status"] == "downloaded" for result in results)
    missing = sum(result["status"] == "not_found" for result in results)
    failed = sum(result["status"] == "failed" for result in results)
    print(
        f"Completed: {downloaded} downloaded, "
        f"{missing} unavailable, {failed} failed."
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

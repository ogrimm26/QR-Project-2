"""Download same-venue Bybit linear/inverse daily public trade archives."""
from __future__ import annotations

import argparse

from alphaforge.bybit_trades import download_bybit_trade_archives


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Bybit public linear/inverse daily trade archives."
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market", choices=("linear", "inverse"), default="linear")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--output-dir", default="data/raw/bybit_trades")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    results = download_bybit_trade_archives(
        args.symbol.upper(),
        args.start_date,
        args.end_date,
        market=args.market,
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

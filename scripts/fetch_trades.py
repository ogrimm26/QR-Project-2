"""Fetch recent public Binance trades. Example: python scripts/fetch_trades.py --symbol BTC/USDT"""
import argparse
from alphaforge.market_data import fetch_recent_trades, save_trades

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--pages", type=int, default=20)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", default="data/raw/btcusdt_trades.parquet")
    args = parser.parse_args()
    trades = fetch_recent_trades(args.symbol, limit=args.limit, pages=args.pages)
    path = save_trades(trades, args.output)
    print(f"Saved {len(trades):,} trades to {path}")

if __name__ == "__main__":
    main()

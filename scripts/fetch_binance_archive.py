"""Download historical Binance Spot daily aggTrades archives."""
import argparse
from alphaforge.market_data import fetch_binance_daily_aggtrades, save_trades

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--output", default="data/raw/btcusdt_aggtrades.parquet")
    args = parser.parse_args()
    trades = fetch_binance_daily_aggtrades(
        args.symbol, args.start_date, args.end_date)
    path = save_trades(trades, args.output)
    print(f"Saved {len(trades):,} aggregate trade events to {path}")

if __name__ == "__main__":
    main()

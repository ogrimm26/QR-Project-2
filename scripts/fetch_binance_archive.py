"""Download historical Binance Spot aggTrades monthly archives."""
import argparse
from alphaforge.market_data import fetch_binance_monthly_aggtrades, save_trades

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--start-month", required=True, help="YYYY-MM")
    parser.add_argument("--end-month", required=True, help="YYYY-MM")
    parser.add_argument("--output", default="data/raw/btcusdt_aggtrades.parquet")
    args = parser.parse_args()
    trades = fetch_binance_monthly_aggtrades(
        args.symbol, args.start_month, args.end_month)
    path = save_trades(trades, args.output)
    print(f"Saved {len(trades):,} aggregate trade events to {path}")

if __name__ == "__main__":
    main()

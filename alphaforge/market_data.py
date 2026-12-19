"""Public-market data adapters. Raw exchange responses are persisted as tabular data."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def fetch_recent_trades(symbol: str = "BTC/USDT", exchange_id: str = "binance",
                        limit: int = 1000, pages: int = 5) -> pd.DataFrame:
    """Fetch recent public trades through CCXT; no API key is required.

    Binance pagination uses trade IDs to avoid skipping trades sharing a
    millisecond timestamp. Other exchanges use timestamp pagination and inherit
    their exchange-specific retention and pagination limitations. This is not
    a full historical archive.
    """
    try:
        import ccxt
    except ImportError as exc:
        raise RuntimeError("Install the 'data' extra: pip install -e '.[data]'") from exc
    if limit < 1 or pages < 1:
        raise ValueError("limit and pages must be positive")
    if not hasattr(ccxt, exchange_id):
        raise ValueError(f"Unsupported CCXT exchange: {exchange_id}")
    exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    if not exchange.has.get("fetchTrades"):
        raise ValueError(f"{exchange_id} does not support fetch_trades")
    exchange.load_markets()
    if symbol not in exchange.markets:
        raise ValueError(f"Unknown symbol {symbol} on {exchange_id}")
    rows = []
    since = None
    params = {}
    for page in range(pages):
        batch = exchange.fetch_trades(symbol, since=since, limit=limit, params=params)
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]
        if exchange_id == "binance" and str(last.get("id", "")).isdigit():
            params = {"fromId": int(last["id"]) + 1}
        else:
            next_since = int(last["timestamp"]) + 1
            if since is not None and next_since <= since:
                break
            since = next_since
        if len(batch) < limit:
            break
    if not rows:
        return pd.DataFrame(columns=["timestamp", "price", "size", "side", "trade_id"])
    frame = pd.DataFrame([{
        "timestamp": pd.to_datetime(x["timestamp"], unit="ms", utc=True),
        "price": float(x["price"]), "size": float(x["amount"]),
        "side": 1 if x.get("side") == "buy" else -1,
        "trade_id": str(x.get("id", "")),
    } for x in rows if x.get("side") in {"buy", "sell"}])
    if not frame.empty and frame["trade_id"].ne("").all():
        frame = frame.drop_duplicates("trade_id")
    return frame.sort_values("timestamp").reset_index(drop=True)

def save_trades(trades: pd.DataFrame, path: str | Path) -> Path:
    """Persist trades in parquet or CSV format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        trades.to_csv(path, index=False)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        trades.to_parquet(path, index=False)
    else:
        raise ValueError("Use .parquet or .csv")
    return path

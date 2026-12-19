"""Public-market data adapters. Raw exchange responses are persisted as tabular data."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import requests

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

def fetch_binance_monthly_aggtrades(symbol: str, start_month: str,
                                    end_month: str) -> pd.DataFrame:
    """Download Binance Spot monthly aggTrades archives for YYYY-MM bounds.

    Binance Spot timestamps are milliseconds before 2025-01 and microseconds
    from 2025-01 onward. Buyer-maker=True means the aggressor was a seller.
    """
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M")
    if start > end:
        raise ValueError("start_month must not be after end_month")
    market_symbol = symbol.replace("/", "").replace("-", "").upper()
    frames = []
    month = start
    while month <= end:
        label = str(month)
        filename = f"{market_symbol}-aggTrades-{label}.zip"
        url = (f"https://data.binance.vision/data/spot/monthly/aggTrades/"
               f"{market_symbol}/{filename}")
        response = requests.get(url, timeout=90)
        if response.status_code == 404:
            raise FileNotFoundError(f"Binance archive not found: {url}")
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as archive:
            csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found in archive {filename}")
            raw = pd.read_csv(archive.open(csv_names[0]), header=None,
                              names=["trade_id", "price", "size", "first_trade_id",
                                     "last_trade_id", "timestamp_raw",
                                     "is_buyer_maker", "is_best_match"])
        raw["timestamp_raw"] = pd.to_numeric(raw["timestamp_raw"], errors="coerce")
        raw = raw.dropna(subset=["timestamp_raw", "price", "size"])
        unit = "us" if month >= pd.Period("2025-01", freq="M") else "ms"
        buyer_maker = raw["is_buyer_maker"].astype(str).str.lower().isin(
            {"true", "1"})
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(raw["timestamp_raw"].astype("int64"),
                                        unit=unit, utc=True),
            "price": pd.to_numeric(raw["price"]),
            "size": pd.to_numeric(raw["size"]),
            "side": (~buyer_maker).map({True: 1, False: -1}).to_numpy(),
            "trade_id": raw["trade_id"].astype(str),
        })
        frames.append(frame)
        month += 1
    if not frames:
        return pd.DataFrame(columns=["timestamp", "price", "size", "side", "trade_id"])
    return pd.concat(frames, ignore_index=True).sort_values(
        "timestamp").drop_duplicates("trade_id").reset_index(drop=True)

def fetch_binance_daily_aggtrades(symbol: str, start_date: str,
                                  end_date: str) -> pd.DataFrame:
    """Download Binance Spot daily aggTrades archives for inclusive YYYY-MM-DD bounds."""
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start > end:
        raise ValueError("start_date must not be after end_date")
    market_symbol = symbol.replace("/", "").replace("-", "").upper()
    frames = []
    for day in pd.date_range(start, end, freq="D"):
        label = day.strftime("%Y-%m-%d")
        filename = f"{market_symbol}-aggTrades-{label}.zip"
        url = (f"https://data.binance.vision/data/spot/daily/aggTrades/"
               f"{market_symbol}/{filename}")
        response = requests.get(url, timeout=90)
        if response.status_code == 404:
            raise FileNotFoundError(f"Binance archive not found: {url}")
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as archive:
            csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found in archive {filename}")
            raw = pd.read_csv(archive.open(csv_names[0]), header=None,
                              names=["trade_id", "price", "size", "first_trade_id",
                                     "last_trade_id", "timestamp_raw",
                                     "is_buyer_maker", "is_best_match"])
        raw["timestamp_raw"] = pd.to_numeric(raw["timestamp_raw"], errors="coerce")
        raw = raw.dropna(subset=["timestamp_raw", "price", "size"])
        unit = "us" if day >= pd.Timestamp("2025-01-01") else "ms"
        buyer_maker = raw["is_buyer_maker"].astype(str).str.lower().isin(
            {"true", "1"})
        frames.append(pd.DataFrame({
            "timestamp": pd.to_datetime(raw["timestamp_raw"].astype("int64"),
                                        unit=unit, utc=True),
            "price": pd.to_numeric(raw["price"]),
            "size": pd.to_numeric(raw["size"]),
            "side": (~buyer_maker).map({True: 1, False: -1}).to_numpy(),
            "trade_id": raw["trade_id"].astype(str),
        }))
    return pd.concat(frames, ignore_index=True).sort_values(
        "timestamp").drop_duplicates("trade_id").reset_index(drop=True)

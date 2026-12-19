from io import BytesIO
from zipfile import ZipFile
import pandas as pd
from alphaforge import market_data

def test_binance_daily_archive_normalizes_microseconds(monkeypatch):
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr(
            "BTCUSDT-aggTrades-2025-01-01.csv",
            "1,100.0,0.5,1,1,1735689600010866,False,True\n")
    class Response:
        status_code = 200
        content = payload.getvalue()
        def raise_for_status(self):
            return None
    monkeypatch.setattr(market_data.requests, "get", lambda *args, **kwargs: Response())
    trades = market_data.fetch_binance_daily_aggtrades(
        "BTC/USDT", "2025-01-01", "2025-01-01")
    assert trades.loc[0, "timestamp"] == pd.Timestamp(
        "2025-01-01 00:00:00.010866", tz="UTC")
    assert trades.loc[0, "side"] == 1

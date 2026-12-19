"""Free public-data adapters with point-in-time and provenance support."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any
import pandas as pd
import requests

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"

def _fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _metadata(provider: str, request: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "provider": provider, "request": request,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame), "columns": list(frame.columns),
        "sha256": _fingerprint(frame),
    }

def fetch_fred_series(series_ids: list[str] | tuple[str, ...], start_date: str,
                      end_date: str, *, api_key: str | None = None,
                      vintage_date: str | None = None, all_vintages: bool = False,
                      timeout: int = 30
                      ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch tidy FRED observations; vintage_date requests an ALFRED vintage."""
    key = api_key or os.getenv("FRED_API_KEY")
    if not key:
        raise ValueError("Set FRED_API_KEY or pass api_key to use FRED.")
    ids = list(dict.fromkeys(str(x).strip().upper() for x in series_ids))
    if not ids or any(not x for x in ids):
        raise ValueError("Provide at least one non-empty FRED series ID.")
    start, end = pd.Timestamp(start_date).date(), pd.Timestamp(end_date).date()
    if start > end:
        raise ValueError("start_date must not be after end_date")
    if vintage_date and all_vintages:
        raise ValueError("Choose either one vintage_date or all_vintages, not both.")
    vintage = pd.Timestamp(vintage_date).date().isoformat() if vintage_date else None
    rows: list[dict[str, Any]] = []
    for series_id in ids:
        params = {"series_id": series_id, "api_key": key, "file_type": "json",
                  "observation_start": start.isoformat(), "observation_end": end.isoformat(),
                  "limit": 100000, "offset": 0}
        if vintage:
            params.update({"realtime_start": vintage, "realtime_end": vintage})
        elif all_vintages:
            params.update({"realtime_start": "1776-07-04", "realtime_end": "9999-12-31"})
        while True:
            response = requests.get(FRED_OBSERVATIONS_URL, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if "error_code" in payload:
                raise ValueError(f"FRED {series_id}: {payload.get('error_message', 'API error')}")
            observations = payload.get("observations", [])
            for obs in observations:
                rows.append({
                    "date": pd.Timestamp(obs["date"]), "series_id": series_id,
                    "value": pd.to_numeric(obs.get("value"), errors="coerce"),
                    "realtime_start": obs.get("realtime_start"),
                    "realtime_end": obs.get("realtime_end"),
                })
            count = int(payload.get("count", len(observations)))
            params["offset"] += len(observations)
            if not observations or params["offset"] >= count:
                break
    columns = ["date", "series_id", "value", "realtime_start", "realtime_end"]
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values(["date", "series_id"]).reset_index(drop=True)
    request = {"series_ids": ids, "start_date": start.isoformat(),
               "end_date": end.isoformat(), "vintage_date": vintage,
               "all_vintages": all_vintages, "endpoint": FRED_OBSERVATIONS_URL}
    return frame, _metadata("FRED/ALFRED", request, frame)

def fetch_yahoo_history(tickers: list[str] | tuple[str, ...], start_date: str,
                        end_date: str, *, interval: str = "1d",
                        auto_adjust: bool = False
                        ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Yahoo historical prices into a stable long-form OHLCV table.

    The end date is exclusive, following yfinance. Adjusted prices are not
    substituted for raw prices unless auto_adjust is explicitly requested.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance with: pip install yfinance") from exc
    symbols = list(dict.fromkeys(str(x).strip().upper() for x in tickers))
    if not symbols or any(not x for x in symbols):
        raise ValueError("Provide at least one non-empty Yahoo ticker.")
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start >= end:
        raise ValueError("end_date must be after start_date (exclusive)")
    allowed = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h",
               "1d", "5d", "1wk", "1mo", "3mo"}
    if interval not in allowed:
        raise ValueError(f"Unsupported interval: {interval}")
    frames = []
    for ticker in symbols:
        raw = yf.download(ticker, start=start_date, end=end_date, interval=interval,
                          auto_adjust=auto_adjust, actions=False, progress=False,
                          threads=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker in raw.columns.get_level_values(-1):
                raw.columns = raw.columns.get_level_values(0)
            elif ticker in raw.columns.get_level_values(0):
                raw.columns = raw.columns.get_level_values(1)
            else:
                raw.columns = raw.columns.get_level_values(0)
        raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
        raw.index = pd.to_datetime(raw.index, utc=True)
        raw.index.name = "timestamp"
        raw = raw.reset_index()
        if "adj_close" not in raw and "close" in raw:
            raw["adj_close"] = raw["close"]
        for col in ("open", "high", "low", "close", "adj_close", "volume"):
            if col not in raw:
                raw[col] = pd.NA
        raw["ticker"] = ticker
        frames.append(raw[["timestamp", "ticker", "open", "high", "low",
                           "close", "adj_close", "volume"]])
    columns = ["timestamp", "ticker", "open", "high", "low", "close",
               "adj_close", "volume"]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    if not frame.empty:
        frame = frame.sort_values(["timestamp", "ticker"]).reset_index(drop=True)
    request = {"tickers": symbols, "start_date": start.isoformat(),
               "end_date_exclusive": end.isoformat(), "interval": interval,
               "auto_adjust": auto_adjust, "client": "yfinance"}
    return frame, _metadata("Yahoo Finance via yfinance", request, frame)

def metadata_json(metadata: dict[str, Any]) -> str:
    """Serialize provenance metadata for a sidecar download."""
    return json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)

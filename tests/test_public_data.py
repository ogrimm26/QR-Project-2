import pandas as pd
import pytest
from alphaforge import public_data


def test_fred_fetches_multiple_series_and_historical_vintage(monkeypatch):
    calls = []
    class Response:
        def raise_for_status(self):
            return None
        def json(self):
            return {"observations": [
                {"date": "2020-01-01", "value": "1.25",
                 "realtime_start": "2020-02-01", "realtime_end": "2020-03-01"},
                {"date": "2020-02-01", "value": ".",
                 "realtime_start": "2020-03-01", "realtime_end": "9999-12-31"},
            ]}
    def fake_get(url, params, timeout):
        calls.append(params)
        return Response()
    monkeypatch.setattr(public_data.requests, "get", fake_get)
    frame, metadata = public_data.fetch_fred_series(
        ["DGS10", "CPIAUCSL"], "2020-01-01", "2020-02-29",
        api_key="test-key", vintage_date="2020-03-01")
    assert len(calls) == 2
    assert all(c["realtime_start"] == "2020-03-01" for c in calls)
    assert frame["series_id"].nunique() == 2
    assert frame["value"].isna().sum() == 2
    assert metadata["provider"] == "FRED/ALFRED"
    assert len(metadata["sha256"]) == 64


def test_fred_requires_key_and_valid_dates(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FRED_API_KEY"):
        public_data.fetch_fred_series(["DGS10"], "2020-01-01", "2020-02-01")
    with pytest.raises(ValueError, match="after"):
        public_data.fetch_fred_series(
            ["DGS10"], "2020-02-01", "2020-01-01", api_key="test")


def test_yahoo_normalises_multiindex_and_records_adjustment(monkeypatch):
    import yfinance as yf
    index = pd.date_range("2024-01-01", periods=2, freq="D")
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["SPY"]])
    raw = pd.DataFrame(
        [[100, 102, 99, 101, 100, 1000], [101, 103, 100, 102, 101, 1100]],
        index=index, columns=columns)
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: raw.copy())
    frame, metadata = public_data.fetch_yahoo_history(["SPY"], "2024-01-01", "2024-01-04")
    assert frame["ticker"].unique().tolist() == ["SPY"]
    assert frame["close"].tolist() == [101, 102]
    assert frame["adj_close"].tolist() == [100, 101]
    assert metadata["request"]["auto_adjust"] is False
    assert len(metadata["sha256"]) == 64


def test_yahoo_handles_empty_provider_response(monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    frame, metadata = public_data.fetch_yahoo_history(
        ["NOPE"], "2024-01-01", "2024-01-02")
    assert frame.empty
    assert metadata["rows"] == 0


def test_provenance_serialisation_is_stable():
    payload = {"provider": "test", "rows": 1, "sha256": "abc"}
    assert public_data.metadata_json(payload) == public_data.metadata_json(payload)



def test_fred_can_fetch_all_vintages_with_offset_pagination(monkeypatch):
    calls = []
    class Response:
        def __init__(self, offset):
            self.offset = offset
        def raise_for_status(self):
            return None
        def json(self):
            if self.offset == 0:
                return {"count": 2, "observations": [
                    {"date": "2020-01-01", "value": "1.0",
                     "realtime_start": "2020-01-02", "realtime_end": "2020-02-01"}
                ]}
            return {"count": 2, "observations": [
                {"date": "2020-01-01", "value": "1.2",
                 "realtime_start": "2020-02-02", "realtime_end": "9999-12-31"}
            ]}
    def fake_get(url, params, timeout):
        calls.append(params.copy())
        return Response(params["offset"])
    monkeypatch.setattr(public_data.requests, "get", fake_get)
    frame, metadata = public_data.fetch_fred_series(
        ["DGS10"], "2020-01-01", "2020-01-31",
        api_key="test-key", all_vintages=True,
    )
    assert [call["offset"] for call in calls] == [0, 1]
    assert calls[0]["realtime_start"] == "1776-07-04"
    assert calls[0]["realtime_end"] == "9999-12-31"
    assert frame["value"].tolist() == [1.0, 1.2]
    assert metadata["request"]["all_vintages"] is True


def test_fred_rejects_conflicting_vintage_modes():
    with pytest.raises(ValueError, match="either one vintage"):
        public_data.fetch_fred_series(
            ["DGS10"], "2020-01-01", "2020-01-31",
            api_key="test-key", vintage_date="2020-02-01", all_vintages=True,
        )

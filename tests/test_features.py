import numpy as np
import pandas as pd
import pytest
from alphaforge.features import daily_features, forward_return, trade_features
from alphaforge.hypotheses import HYPOTHESES

def test_trade_features_are_trailing_and_well_formed():
    n = 100
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="min"),
                          "price": 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, .001, n))),
                          "size": np.ones(n), "side": np.where(np.arange(n) % 2, 1, -1)})
    out = trade_features(frame, window=10)
    assert out["ofi"].iloc[:9].isna().all()
    assert out["ofi"].dropna().between(-1, 1).all()
    assert out["sign_entropy"].dropna().between(0, np.log(2) + 1e-10).all()

def test_trade_feature_rejects_invalid_side():
    frame = pd.DataFrame({"timestamp": [1, 2, 3], "price": [1, 1, 1],
                          "size": [1, 1, 1], "side": [1, 0, -1]})
    with pytest.raises(ValueError):
        trade_features(frame, 3)

def test_daily_features_do_not_create_forward_labels():
    n = 40
    bars = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n),
                         "open": np.arange(n) + 100, "high": np.arange(n) + 102,
                         "low": np.arange(n) + 99, "close": np.arange(n) + 101,
                         "volume": np.arange(n) + 1000})
    out = daily_features(bars)
    assert "forward_return" not in out.columns
    assert out["realised_vol_20"].iloc[:20].isna().all()

def test_forward_return_alignment():
    close = pd.Series([100., 110., 99., 108.9])
    out = forward_return(close, 1)
    assert out.iloc[0] == pytest.approx(np.log(1.1))
    assert out.iloc[-1] != out.iloc[-1]

def test_hypothesis_registry_is_unique_and_data_gated():
    ids = [h.id for h in HYPOTHESES]
    assert ids == [f"H{i:02d}" for i in range(1, 25)]
    assert len(set(ids)) == len(ids)
    assert any(h.data_tier == "order_book" for h in HYPOTHESES)
    assert any(h.data_tier == "daily_ohlcv" for h in HYPOTHESES)



def test_daily_features_reject_duplicate_dates_and_nonfinite_ohlcv():
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
        "open": [100.0, 101.0], "high": [102.0, 103.0],
        "low": [99.0, 100.0], "close": [101.0, 102.0],
        "volume": [1000.0, 1100.0],
    })
    with pytest.raises(ValueError, match="unique dates"):
        daily_features(bars)
    bars.loc[1, "date"] = pd.Timestamp("2024-01-02")
    bars.loc[1, "close"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        daily_features(bars)

import numpy as np
import pandas as pd
import pytest
from alphaforge.macro_features import build_macro_asof_panel, build_macro_market_panel


def _vintages():
    return pd.DataFrame([
        {"date": "2020-01-01", "series_id": "DGS10", "value": 1.0, "realtime_start": "2020-01-02"},
        {"date": "2020-01-01", "series_id": "DGS10", "value": 1.2, "realtime_start": "2020-02-02"},
        {"date": "2020-02-01", "series_id": "DGS10", "value": 1.5, "realtime_start": "2020-02-03"},
        {"date": "2020-01-01", "series_id": "DGS2", "value": 0.5, "realtime_start": "2020-01-02"},
        {"date": "2020-02-01", "series_id": "DGS2", "value": 0.7, "realtime_start": "2020-02-03"},
    ])


def test_asof_panel_uses_latest_vintage_known_before_decision():
    panel = build_macro_asof_panel(
        _vintages(), ["2020-01-02", "2020-02-02", "2020-02-03", "2020-02-04"],
        transforms=("level", "change"), spread_pairs=(("DGS10", "DGS2"),),
    ).set_index("decision_date")
    assert np.isnan(panel.loc[pd.Timestamp("2020-01-02", tz="UTC"), "DGS10__level"])
    assert panel.loc[pd.Timestamp("2020-02-02", tz="UTC"), "DGS10__level"] == 1.0
    assert panel.loc[pd.Timestamp("2020-02-03", tz="UTC"), "DGS10__level"] == 1.2
    assert panel.loc[pd.Timestamp("2020-02-04", tz="UTC"), "DGS10__level"] == 1.5
    assert panel.loc[pd.Timestamp("2020-02-04", tz="UTC"), "DGS10_DGS2_spread"] == 0.8


def test_asof_panel_computes_changes_from_vintage_consistent_history():
    panel = build_macro_asof_panel(_vintages(), ["2020-02-04"], transforms=("level", "change"))
    assert panel.loc[0, "DGS10__change"] == pytest.approx(0.3)
    assert panel.loc[0, "DGS2__change"] == pytest.approx(0.2)


def test_market_panel_keeps_forward_target_separate_and_features_point_in_time():
    market = pd.DataFrame({
        "date": pd.date_range("2020-02-01", periods=4, freq="D"),
        "close": [100.0, 101.0, 100.0, 103.0],
    })
    panel = build_macro_market_panel(_vintages(), market, horizon=1, transforms=("level",))
    assert panel.loc[0, "DGS10__level"] == 1.0
    assert panel.loc[1, "DGS10__level"] == 1.0
    assert panel.loc[2, "DGS10__level"] == 1.2
    assert panel.loc[3, "DGS10__level"] == 1.5
    assert panel.loc[0, "target_forward_log_return"] == pytest.approx(np.log(101 / 100))
    assert panel["target_forward_log_return"].isna().iloc[-1]


def test_asof_panel_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="missing columns"):
        build_macro_asof_panel(pd.DataFrame({"date": []}), ["2020-01-01"])
    with pytest.raises(ValueError, match="positive"):
        build_macro_asof_panel(_vintages(), ["2020-01-01"], yoy_periods=0)


def test_asof_panel_supports_series_specific_yoy_lags():
    panel = build_macro_asof_panel(
        _vintages(), ["2020-02-04"],
        transforms=("yoy_pct_change",),
        yoy_periods={"DGS10": 1, "DGS2": 1},
    )
    assert panel.loc[0, "DGS10__yoy_pct_change"] == pytest.approx(0.25)
    assert panel.loc[0, "DGS2__yoy_pct_change"] == pytest.approx(0.4)

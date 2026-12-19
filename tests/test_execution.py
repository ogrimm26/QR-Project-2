import numpy as np
import pandas as pd
import pytest

from alphaforge.execution import simulate_execution


def _market(n=40):
    timestamps = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    close = 100 * np.exp(np.arange(n) * 0.001)
    return pd.DataFrame({
        "timestamp": timestamps,
        "close": close,
        "volume": np.full(n, 100_000.0),
    })


def _predictions(n=40, value=1.0):
    timestamps = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    return pd.DataFrame({"timestamp": timestamps, "prediction": np.full(n, value)})


def test_execution_delay_prevents_same_timestamp_position_use():
    market = _market()
    predictions = _predictions()
    result, metrics = simulate_execution(
        predictions, market, execution_delay=1,
        fee_bps=0, half_spread_bps=0, slippage_bps=0,
        impact_coefficient_bps=0,
    )
    assert metrics["status"] == "completed"
    assert result.position.iloc[0] == 0
    assert result.position.iloc[1] == 1
    assert result.forward_return.iloc[1] == pytest.approx(
        market.close.iloc[2] / market.close.iloc[1] - 1
    )


def test_costs_reduce_net_return_and_impact_is_reported():
    market = _market()
    predictions = _predictions()
    _, frictionless = simulate_execution(
        predictions, market, fee_bps=0, half_spread_bps=0,
        slippage_bps=0, impact_coefficient_bps=0,
    )
    result, costly = simulate_execution(
        predictions, market, fee_bps=1, half_spread_bps=2,
        slippage_bps=1, impact_coefficient_bps=10,
    )
    assert costly["net_return"] < frictionless["net_return"]
    assert costly["impact_modelled"] is True
    assert result.impact_bps.max() > 0
    assert costly["total_turnover"] == pytest.approx(1.0)


def test_execution_without_volume_disables_impact_explicitly():
    _, metrics = simulate_execution(
        _predictions(), _market().drop(columns="volume"),
        impact_coefficient_bps=100,
    )
    assert metrics["impact_modelled"] is False
    assert np.isnan(metrics["mean_participation"])


def test_linear_positions_respect_leverage_cap():
    predictions = _predictions(value=3.0)
    result, _ = simulate_execution(
        predictions, _market(), position_mode="linear",
        max_leverage=0.5, fee_bps=0, half_spread_bps=0,
        slippage_bps=0, impact_coefficient_bps=0,
    )
    assert result.position.abs().max() == pytest.approx(0.5)


def test_execution_rejects_duplicate_timestamps_and_invalid_costs():
    duplicated = pd.concat([_predictions(), _predictions().iloc[[0]]])
    with pytest.raises(ValueError, match="unique"):
        simulate_execution(duplicated, _market())
    with pytest.raises(ValueError, match="non-negative"):
        simulate_execution(_predictions(), _market(), fee_bps=-1)



def test_execution_rejects_predictions_outside_price_timestamp_index():
    market = _market()
    predictions = _predictions()
    predictions.loc[len(predictions) - 1, "timestamp"] = (
        market.timestamp.iloc[-1] + pd.Timedelta(minutes=1)
    )

    with pytest.raises(ValueError, match="prediction timestamps must be present"):
        simulate_execution(predictions, market)



def test_holding_period_uses_overlapping_equal_weight_cohorts():
    result, metrics = simulate_execution(
        _predictions(n=12), _market(n=12), execution_delay=1,
        holding_period_bars=3, fee_bps=0, half_spread_bps=0,
        slippage_bps=0, impact_coefficient_bps=0,
    )
    assert result.position.iloc[:4].tolist() == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
    assert result.position.iloc[4:].eq(1.0).all()
    assert metrics["holding_period_bars"] == 3
    assert metrics["total_turnover"] == pytest.approx(1.0)


def test_execution_rejects_nonpositive_holding_period():
    with pytest.raises(ValueError, match="holding period"):
        simulate_execution(_predictions(), _market(), holding_period_bars=0)

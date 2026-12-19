import numpy as np
import pandas as pd
import pytest

from alphaforge.h19_world_order_flow import build_world_order_flow_features


def _panels(days=120):
    rng = np.random.default_rng(1919)
    dates = pd.date_range("2025-01-01", periods=days, freq="D", tz="UTC")
    flow_rows = []
    for currency_index in range(11):
        for date in dates:
            flow_rows.append({
                "date": date,
                "currency": f"CCY{currency_index:02d}",
                "net_order_flow": rng.normal(0, 1) + 0.1 * currency_index,
            })
    crypto_rows = [
        {"date": date, "asset": asset, "return_1": rng.normal(0, 0.02)}
        for date in dates for asset in ("BTC", "ETH", "SOL")
    ]
    return pd.DataFrame(flow_rows), pd.DataFrame(crypto_rows)


def test_h19_world_flow_is_prefix_causal_and_cross_sectional():
    flows, crypto = _panels()
    full = build_world_order_flow_features(flows, crypto, lookback=40, min_periods=15)
    cutoff = pd.Timestamp("2025-04-15", tz="UTC")
    prefix = build_world_order_flow_features(
        flows[flows.date < cutoff], crypto[crypto.date < cutoff],
        lookback=40, min_periods=15,
    )
    expected = full[full.date < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix, expected)
    assert full["world_flow_factor"].notna().sum() > 50
    assert set(full.asset) == {"BTC", "ETH", "SOL"}


def test_h19_requires_minimum_currency_coverage():
    flows, crypto = _panels(60)
    flows = flows[flows.currency.isin(["CCY00", "CCY01", "CCY02", "CCY03"])]
    with pytest.raises(ValueError, match="min_currencies"):
        # The schema is valid, but a stricter minimum cross-section is required.
        build_world_order_flow_features(flows, crypto, min_currencies=5)

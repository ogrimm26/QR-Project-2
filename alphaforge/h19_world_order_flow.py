"""H19: World currency order-flow factors for crypto cross-sectional research."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_world_order_flow_features(
    currency_flows: pd.DataFrame,
    crypto_returns: pd.DataFrame,
    *,
    lookback: int = 60,
    min_periods: int = 20,
    min_currencies: int = 5,
) -> pd.DataFrame:
    """Merge lagged-standardised global currency-flow factors into crypto panel.

    currency_flows schema: date, currency, net_order_flow.
    crypto_returns schema: date, asset, return_1 (the realised return through
    that date, not a forward target). Date must denote a common information
    cutoff at which all currency-flow observations for that date are known.
    If source market closes are asynchronous, the caller must shift each
    currency observation to its first genuinely available crypto decision date.
    """
    flow_required = {"date", "currency", "net_order_flow"}
    crypto_required = {"date", "asset", "return_1"}
    missing_flow = flow_required.difference(currency_flows.columns)
    missing_crypto = crypto_required.difference(crypto_returns.columns)
    if missing_flow:
        raise ValueError(f"currency_flows missing columns: {sorted(missing_flow)}")
    if missing_crypto:
        raise ValueError(f"crypto_returns missing columns: {sorted(missing_crypto)}")
    if lookback < 10 or not 5 <= min_periods <= lookback:
        raise ValueError("invalid flow lookback settings")
    if min_currencies < 2:
        raise ValueError("min_currencies must be at least two")

    flows = currency_flows.copy()
    crypto = crypto_returns.copy()
    flows["date"] = pd.to_datetime(flows["date"], utc=True, errors="coerce")
    crypto["date"] = pd.to_datetime(crypto["date"], utc=True, errors="coerce")
    flows["net_order_flow"] = pd.to_numeric(flows["net_order_flow"], errors="coerce")
    crypto["return_1"] = pd.to_numeric(crypto["return_1"], errors="coerce")
    if flows.empty or crypto.empty or flows["date"].isna().any() or crypto["date"].isna().any():
        raise ValueError("both panels must be non-empty with valid dates")
    if not np.isfinite(flows["net_order_flow"].to_numpy(dtype=float)).all():
        raise ValueError("net_order_flow must be finite")
    if not np.isfinite(crypto["return_1"].to_numpy(dtype=float)).all():
        raise ValueError("crypto return_1 must be finite")
    if flows["currency"].nunique() < min_currencies:
        raise ValueError("currency panel does not meet min_currencies")
    if flows.duplicated(["date", "currency"]).any():
        raise ValueError("currency flows must be unique by date and currency")
    if crypto.duplicated(["date", "asset"]).any():
        raise ValueError("crypto returns must be unique by date and asset")

    flows = flows.sort_values(["currency", "date"], kind="mergesort")
    def trailing_z(series: pd.Series) -> pd.Series:
        prior = series.shift(1)
        rolling = prior.rolling(lookback, min_periods=min_periods)
        scale = rolling.std().where(rolling.std() > 1e-10)
        return (series - rolling.mean()) / scale

    flows["currency_flow_z"] = flows.groupby("currency", sort=False)[
        "net_order_flow"
    ].transform(trailing_z)
    by_date = flows.pivot(
        index="date", columns="currency", values="currency_flow_z"
    ).sort_index()
    coverage = by_date.notna().sum(axis=1)
    world = pd.DataFrame(index=by_date.index)
    world["world_flow_factor"] = by_date.median(axis=1).where(
        coverage >= min_currencies
    )
    world["positive_currency_breadth"] = (
        (by_date > 0).sum(axis=1) / coverage.replace(0, np.nan)
    ).where(coverage >= min_currencies)
    world["cross_currency_flow_dispersion"] = by_date.std(
        axis=1, ddof=1
    ).where(coverage >= min_currencies)
    world["currency_coverage"] = coverage

    output = crypto.merge(world, left_on="date", right_index=True, how="inner")
    return output.sort_values(["date", "asset"], kind="mergesort").reset_index(drop=True)

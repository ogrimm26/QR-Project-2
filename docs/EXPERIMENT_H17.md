# H17 — Cross-asset liquidity commonality

## Research question

Does the common component of liquidity stress across assets forecast a target asset's future risk beyond its own volatility, range, volume and Amihud proxy?

## Construction

For each asset, compute the daily Amihud proxy and log-transform it. Standardise against that asset's trailing rolling mean and standard deviation. At each date, aggregate the available peer-asset z-scores into a leave-one-target-out factor (the target asset is excluded to avoid mechanical self-inclusion) and compute:
- cross-sectional median common liquidity stress;
- breadth: fraction of assets more than one trailing standard deviation above their own liquidity baseline;
- cross-asset dispersion.

The target is forward realised volatility (one-day absolute return for horizon one; forward-window standard deviation for longer horizons). The benchmark and commonality-augmented Ridge models use the same expanding walk-forward folds and horizon purge. A paired moving-block bootstrap compares OOS IC on matched dates.

## Falsifiable tests

1. Does the common factor improve OOS risk forecasts over own-asset features?
2. Is the paired IC difference robustly positive?
3. Does breadth or dispersion add value beyond the median factor?
4. Does the effect survive leave-one-asset-out construction, minimum cross-section changes, alternative liquidity proxies and crisis/quiet subperiods?

## Data and limitations

Requires at least three assets with aligned daily OHLCV. The current measure is based on Amihud-style price-impact proxies; it is not quoted spread, depth, queue imbalance or direct liquidity supply. All cross-sectional values must be computed from assets whose daily bars have closed at the decision time. The experiment is a risk-forecasting test, not a directional alpha strategy.

## Research grounding

- Liu, Bao, Han & Li (2025), *Liquidity commonality in cryptocurrencies*, Finance Research Letters 85, 108187. https://doi.org/10.1016/j.frl.2025.108187. The study reports commonality and weekly seasonality in crypto liquidity measures.
- Dai, Shi & Zhang (2026), *Estimating market liquidity from daily data: Marrying microstructure models and machine learning*, Journal of Financial Markets 79, 101019. https://doi.org/10.1016/j.finmar.2025.101019. This motivates careful low-frequency estimation of liquidity proxies, while also highlighting that OHLCV proxies are estimates rather than direct book measurements.

Neither paper validates the H17 implementation or its target universe.

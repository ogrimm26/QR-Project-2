# H06 — Liquidity volatility

## Research question

Does instability in daily liquidity proxies forecast future realised volatility beyond conventional price-range and volatility features?

## Design

Daily features include realised volatility, true-range percentage, volume surprise, Amihud illiquidity proxy and rolling volatility of that proxy. An expanding walk-forward Ridge comparison tests a baseline against the liquidity-augmented model. The target is forward realised volatility over a configurable horizon; the horizon is purged from training.

## Limitations

Daily OHLCV cannot identify quoted spreads, queue depth or replenishment. Amihud is a price-impact proxy with strong price/volume scaling sensitivity. Results must be checked across liquidity definitions, volatility estimators, assets and regimes, and evaluated for economic value only after a separate trading/execution design.

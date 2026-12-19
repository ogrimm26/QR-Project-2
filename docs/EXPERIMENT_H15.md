# H15 — Mechanism-diverse conditional ensemble

## Research question

Does combining signals from distinct economic mechanisms improve robustness relative to relying on a single strongest signal?

## Prototype

Daily OHLCV features are grouped into trend/volume, range/risk and liquidity-proxy mechanisms. Separate Ridge models are fitted within each expanding training fold. Their forecasts are combined with equal weights, fixed before observing the test fold. Component forecasts and their dispersion are retained for diagnostics.

## Interpretation

Feature-group diversity is not proof of statistical independence or economic mechanism diversity. A stronger study must estimate cross-mechanism dependence on training data, test conditional correlations across regimes, compare equal weighting with shrinkage and constrained optimisation, and evaluate net performance under common execution assumptions.

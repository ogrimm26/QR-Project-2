# H09 — Shock recovery half-life

## Research question

Does the time required for a market to recover half of a flow-induced price displacement predict subsequent reversal?

## Executable proxy

Extreme rolling OFI z-scores identify candidate shocks. For shocks whose contemporaneous price move is aligned with signed flow, the feature builder tracks the signed displacement from the shock price and records the first observed bar at which at least half the initial displacement has retraced. The crossing time becomes observable only when the crossing occurs; unresolved events remain missing/censored. A rolling summary and shock age are included in the forecasting comparison.

## Limitations

The initial price displacement is a noisy one-bar trade-price measure, and OFI is calculated from aggregated trades. This is not a structural impact estimate or an order-book recovery half-life. A stronger study needs quote depth, robust event definitions, censoring-aware survival analysis, and sensitivity to shock thresholds and sampling frequency.

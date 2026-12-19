# H01 — Liquidity recovery asymmetry

## Research question

Do downside and upside aggressive-flow shocks exhibit different recovery dynamics, and does the asymmetry contain information about subsequent returns?

## Executable proxy

The current implementation detects extreme rolling OFI z-scores and tracks trade-price displacement from the latest shock. Recovery progress is signed so that movement back against the shock direction is positive. Downside and upside recovery progress are aggregated separately, and their difference is supplied to an expanding walk-forward Ridge comparison against momentum/volatility baselines.

## Important boundary

This is a trade-price response proxy. It does not observe passive quote depth, cancellations, queue replenishment or spread recovery. The hypothesis remains order-book gated; the current result must not be described as measured liquidity recovery. A full test requires quote/message-level data and execution-aware evaluation.

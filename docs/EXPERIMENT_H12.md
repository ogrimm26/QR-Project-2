# H12 — Microstructure-aware cross-asset transfer

## Research question

Does source-to-target transfer improve when assets have similar market-mechanics fingerprints?

## Current baseline

The first implementation compares target-only daily OHLCV training with pooled source-plus-target training. A coarse fingerprint is computed from training-period medians of realised volatility, range, Amihud proxy, volume surprise and liquidity-proxy volatility. Similarity is measured by scaled Euclidean distance, although this initial baseline reports no similarity-optimised donor selection.

## Limitations and next steps

Daily OHLCV is not a rich microstructure representation. The current experiment is a transfer-learning control, not evidence for the stated microstructure mechanism. A proper version needs aligned multi-asset order-book or trade-event data, training-only representation learning, donor selection, leave-one-asset-out validation and careful control for common market shocks.

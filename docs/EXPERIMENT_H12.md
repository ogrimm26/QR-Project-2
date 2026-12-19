# H12 — Similarity-conditioned cross-asset transfer

## Research question

Does source-to-target transfer improve when assets have similar market-mechanics fingerprints?

## Design

The current daily OHLCV prototype compares three training schemes:
1. target-only training;
2. pooled transfer using all eligible source assets;
3. nearest-donor transfer using the k source assets closest to the target.

A coarse fingerprint is computed from training-period medians of realised volatility, range, Amihud proxy, volume surprise and liquidity-proxy volatility. Distance is scaled by target-training feature dispersion. Donor selection is recomputed independently inside each walk-forward fold and never uses test-period features or outcomes.

Source observations are admitted only when their forward-label end date is strictly before the target fold's first test date. The report exposes those label-end cutoffs and the selected donors by fold. OOS summaries include paired moving-block IC differences against target-only training.

## Limitations and next steps

Daily OHLCV is not a rich microstructure representation. This is a transfer-learning control, not evidence for the stated microstructure mechanism. A proper version needs aligned multi-asset order-book or trade-event data, training-only representation learning, leave-one-asset-out validation and controls for common market shocks. The current Euclidean distance and k-nearest donor rule are research choices that must be compared with simple pooled and random-donor controls.

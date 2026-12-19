# H14 — Forecast disagreement as a timing signal

## Research question

Does disagreement between heterogeneous forecasting models identify periods when a directional prediction should be down-weighted, or periods with unusually large absolute moves?

## Design

A Ridge model and a shallow histogram gradient-boosting model are trained independently inside each expanding fold. Their mean is the ensemble forecast; their cross-model standard deviation is a disagreement proxy. A confidence-weighted forecast divides the ensemble mean by one plus disagreement normalised using training-only disagreement dispersion.

The experiment reports mean-forecast and confidence-weighted IC, plus the association between disagreement and absolute forward returns.

## Limitations

Two models do not provide a reliable estimate of epistemic uncertainty. Model disagreement can reflect scale mismatch, misspecification or instability. Future work should use a larger, calibrated ensemble, rolling residual coverage, proper scoring rules and nested tuning. The weighted forecast is a timing diagnostic, not a portfolio strategy.

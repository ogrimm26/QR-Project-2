# H14 — Forecast disagreement as a timing signal

## Research question

Does disagreement between heterogeneous forecasting models identify periods when a directional prediction should be down-weighted, or periods with unusually large absolute moves?

## Design

A Ridge model and a shallow histogram gradient-boosting model are trained independently inside each expanding fold. Their mean is the ensemble forecast; their cross-model standard deviation is a disagreement proxy.

The disagreement scale is estimated using a chronological calibration tail inside the outer training sample. Calibration models are fitted on an earlier prefix separated from the calibration tail by a purge at least as large as the forward-label horizon. The final models are then refitted on the full outer training sample before producing test predictions. This avoids using in-sample disagreement as the calibration distribution.

The report compares mean-forecast and confidence-weighted OOS IC using a shared moving-block interval and a paired block-bootstrap difference on matched timestamps.

## Limitations

Two models do not provide a reliable estimate of epistemic uncertainty. Model disagreement can reflect scale mismatch, misspecification or instability. The calibration scale is not a calibrated predictive distribution. Future work should use a larger ensemble, cross-fitted residual calibration, proper scoring rules and nested tuning. The weighted forecast is a timing diagnostic, not a portfolio strategy.

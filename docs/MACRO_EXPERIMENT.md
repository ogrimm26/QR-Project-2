# Macro-financial experiment protocol

The macro experiment compares two Ridge models on exactly the same outer
walk-forward test timestamps:

- Market-only baseline: lagged market return and realised-volatility features.
- Macro-augmented challenger: the same market features plus point-in-time
  macro levels, changes and yield-curve spreads.

Imputation, scaling and model fitting occur inside each training fold.
Expanding folds use an embargo equal to the forward-return horizon. The common
OOS reporting layer calculates pooled rank IC, block-bootstrap intervals,
circular-shift diagnostics, fold stability and a paired block-bootstrap
incremental IC against the baseline.

This is a first falsifiable baseline, not a claim that macro variables predict
returns. The final holdout, transaction costs, realistic publication timing,
multiple-testing correction across the full frozen family and robustness
across market regimes remain required before any economic interpretation.

For daily yield series, use changes/spreads rather than interpreting a
12-observation "year-over-year" transform as annual. The generic macro panel's
12-period YoY feature is intended for monthly series such as CPI and
unemployment.

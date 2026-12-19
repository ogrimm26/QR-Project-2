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


## Volatility-regime robustness

Each outer fold estimates the median of lagged realised volatility using
training observations only. Held-out dates are labelled high- or low-volatility
relative to that threshold. The report includes regime-conditioned OOS metrics
and paired macro-versus-market incremental IC. These are conditional diagnostics,
not a search for the best threshold: the median rule is fixed in advance and
must not be tuned against the test results.


## Price basis

The dashboard defaults to Yahoo adjusted close for the market target, because
raw close can create artificial return jumps around splits and omit cash
distributions. Raw close remains selectable and is recorded in the experiment
configuration. Treat adjusted-close history as a provider-derived total-return
proxy; it is not a point-in-time corporate-action database, and its construction
should be checked before interpreting results around corporate events.

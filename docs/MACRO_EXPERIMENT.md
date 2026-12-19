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


## Macro-state conditional diagnostics

In addition to volatility, the experiment reports three fixed state partitions
when their source series are present:

- **Policy shifts:** absolute change in FEDFUNDS at or above the training-fold
  75th percentile. This is a coarse policy-rate-change proxy, not a meeting-day
  or monetary-policy-surprise indicator.
- **Inflation acceleration:** CPI year-over-year inflation change at or above
  the training-fold median. This is inflation momentum, not the inflation level
  or a real-time inflation surprise.
- **Credit stress:** BAA10Y minus AAA10Y spread at or above the training-fold
  median. This is a broad corporate-credit spread proxy, not a default-risk
  measure or recession label.

Each fold estimates its threshold from its training observations only; test
dates are classified using that frozen threshold. Missing state observations
are labelled `unclassified`. The output reports conditional model metrics,
paired incremental IC, and the exact threshold used in each fold. The rules
are fixed before seeing held-out outcomes and are not optimised for performance.

These splits are exploratory and can produce small, imbalanced groups. Always
inspect observation counts and confidence intervals; do not infer a causal
macro shock from these labels. Conditional rank IC is descriptive. A formal
conditional predictive-ability test and a final untouched holdout remain
separate future steps.

Conditional regime-level circular-shift p-values also receive a single
Benjamini–Hochberg adjustment across all reported model-by-state cells. This
does not correct for unregistered experiments or for the broader research
programme; the full ledger-level correction remains necessary.

## Conditional forecast-loss inference

For each state partition, H20 additionally aligns market-only and macro-model
predictions by timestamp and computes the paired absolute-error differential
`|e_market| - |e_macro|`. Positive values indicate lower macro-model MAE.
A two-sided HAC t-test is reported with a Bartlett/Newey–West variance
estimator and at least five lags (or more when the forward horizon requires
it). A 95% interval and a global Benjamini–Hochberg adjustment across all
reported state-level loss tests are included. Cells with fewer than 20 matched
observations are descriptive and receive no inferential p-value.

This is a conditional forecast-loss diagnostic, not a full Giacomini–White
conditional predictive-ability test: it does not estimate a general
conditioning-variable regression or establish a stable decision rule. The
HAC approximation can be weak in small or highly persistent samples. Inspect
state counts and run sensitivity checks before interpreting significance.

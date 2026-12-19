# Strict leave-one-asset-out transfer protocol

## Question

Does a model trained on a set of source assets transfer to an asset that was
never used for fitting, preprocessing calibration, baseline construction or
domain-shift calibration?

This protocol is deliberately stricter than H12's target-adaptation experiment.
Each asset is held out in turn. Its entire history is excluded from the source
training pool for every fold, including its earlier observations.

## Fold construction

For each held-out asset:

1. Build causal daily OHLCV features independently within each asset.
2. Construct the forward log-return label and its label-end date.
3. Define expanding walk-forward test blocks on the held-out asset's dates.
4. Pool source observations from all other assets only when the source label
   has fully matured strictly before the held-out test block starts.
5. Fit imputation, scaling and Ridge regression on those source observations.
6. Predict the held-out test block. A source-training-mean forecast is retained
   as a deliberately simple reference baseline.

No held-out asset row is used in model fitting or any training-derived
transformation. The test target is used only for post-prediction scoring.

## Domain shift

For each fold, the diagnostic is the root-mean-square robust z-distance of
held-out test features from the pooled source-training distribution. The
center and scale are the source-only median and interquartile range. Features
with zero IQR are excluded from the distance.

This quantity is descriptive. It is not a probability, calibrated OOD score,
or acceptance threshold. No automatic fallback is triggered. A threshold must
be selected on separate validation assets and frozen before the final held-out
asset evaluation.

## Interpretation

Report results by held-out asset and fold. Do not pool all asset rows into a
single headline score without also showing the per-asset distribution and
sample counts. Compare the transferred model with the source-mean baseline
on the same held-out timestamps.

A successful test on synthetic panels validates leakage controls and software
mechanics only. It is not empirical evidence of cross-asset alpha.

## Scope limits

- Daily OHLCV features are coarse proxies; they cannot establish queue,
  replenishment, participant or order-book mechanisms.
- Different asset calendars and stale/missing observations need explicit
  handling before production use. The current implementation uses each
  held-out asset's calendar and source observations whose labels mature before
  each test start; it does not fabricate synchronized bars.
- Currency, contract multiplier, tick size, trading hours and corporate-action
  differences are not normalized automatically.
- A source-only model may fail under severe domain shift. The diagnostic is
  reported, not used to conceal that failure with a test-informed fallback.
- For each final claim, preserve asset universe, data fingerprints, feature
  definitions, cost assumptions, code commit and a final untouched time period.

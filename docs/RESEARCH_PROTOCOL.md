# Research protocol

## Experiment lifecycle

1. Register a falsifiable hypothesis before examining the holdout.
2. Specify universe, timestamp convention, decision time, label horizon and data tier.
3. Freeze feature definitions and benchmark models.
4. Use expanding walk-forward folds. Purge overlapping labels and embargo at least the label horizon where observations overlap.
5. Tune only inside training/validation windows. Keep a final untouched holdout.
6. Report predictive metrics and executable economics separately.
7. Record every attempted experiment, including null and negative results.
8. Apply a multiple-testing correction across the full search family, not only the winning model.

## Execution standard

Predictive evaluation and trading simulation are separate. Export OOS predictions and evaluate them with the common execution simulator using an explicit timestamp alignment, execution delay, position rule, fee, half-spread, slippage and participation-based impact assumption. Report gross and net returns, turnover, exposure, drawdown and the exact cost configuration. Calibrate assumptions to the instrument and venue before interpreting results economically.

## Minimum reporting

- Pearson and Spearman IC, with confidence intervals.
- Long-short spread and monotonicity by prediction quantile.
- Gross and net returns, turnover, costs, drawdown and exposure.
- Stability by asset, year, volatility regime and liquidity regime.
- Model calibration and forecast uncertainty.
- Ablations: price-only, flow-only, liquidity-only, interaction-only.
- Complexity and redundancy for discovered symbolic expressions.

## Data tiers

- daily_ohlcv: daily bars; useful for liquidity proxies and lower-frequency tests.
- trades: timestamped trade prints with aggressor side and size.
- order_book: timestamped depth updates or snapshots.
- multi_venue: synchronised data from multiple venues.

A hypothesis cannot be marked empirically tested unless its required data tier is met. Synthetic data is permitted for software tests only.


## Reproducibility and uncertainty

The SQLite ledger stores canonical configuration hashes and append-only run records. Identical configurations share a configuration identity but each execution receives its own run identifier. Dataset SHA-256 fingerprints should be recorded alongside source name, timestamp convention, filters and sampling rules. The ledger is local to the running application unless explicitly backed up or shared.

Use moving-block bootstrap intervals for time-dependent statistics. The block length is a modelling choice and should be reported and stress-tested; a single block length does not establish robustness. Bootstrap intervals quantify sampling uncertainty conditional on the observed sample and do not correct data snooping. Apply family-wide multiple-testing adjustment across all attempted hypotheses, feature sets, model families and parameter variants.


## Stronger comparative inference

For feature-augmentation claims, compare the challenger with its baseline on the same out-of-sample timestamps and the same realised target. Report the paired difference in Spearman IC and a moving-block bootstrap interval for that difference. Independent confidence intervals are not a test of the difference. Report fold-level IC dispersion and the fraction of folds with positive IC; pooled results can conceal temporal concentration.

Block resampling must retain missing timestamps in their original positions. Dropping missing rows before sampling can join observations separated by long gaps and create artificial adjacency. Block length is a sensitivity parameter, not a universal constant; test several plausible lengths and disclose the rule used.

The walk-forward splitter's embargo parameter is a pre-test purge: it removes the final training observations so their forward labels do not overlap the test period. It is not a post-test embargo. For a label horizon H, use at least H observations of purge, and verify the actual label-end timestamps when panel data has asset-specific calendars.

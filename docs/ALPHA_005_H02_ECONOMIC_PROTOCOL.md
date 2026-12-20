# ALPHA-005 — H02 entropy economics

## Research question

Do trade-sign entropy and its interaction with signed order flow provide
incremental predictive information that survives delayed execution and
transaction costs?

H02 already compares entropy-only and entropy/flow interaction features with
momentum and flow baselines. ALPHA-005 evaluates those existing forecasts
economically rather than adding new features.

## Target and execution alignment

For a prediction formed at the close of bar t, execution delay d=1 and
forecast/holding horizon h, the target is:

```
target[t] = log(close[t + d + h] / close[t + d])
```

The economic screen holds each forecast for h bars using the shared
overlapping-cohort simulator. Predictions whose complete target interval is
not yet observable are retained in predictive inference to preserve the time
axis, but excluded from the economic screen.

## Frozen experiment grid

- Assets: BTC/USDT and ETH/USDT.
- Periods: 1–7 August and 1–7 September 2026.
- Horizons: 1, 5 and 10 event-time bars.
- Execution delay: one event-time bar.
- Holding period: equal to forecast horizon.
- Five expanding walk-forward folds; purge equal to the horizon.
- Models: Ridge and histogram gradient boosting.
- Feature families: momentum, flow, entropy-only and entropy/flow interaction.
- Cost scenarios: the same optimistic, base and stressed assumptions used in
  ALPHA-001 through ALPHA-004.

Each asset-period job downloads its data once and runs all three horizons.

## Comparisons

For each model separately, compare candidate families against both:
- the momentum baseline;
- the signed-flow baseline.

All families within a model/horizon/cell must share identical OOS timestamps.
The screen reports gross/net return, baseline-relative net return, turnover,
drawdown and cost drag.

## Multiple testing

H02's per-run BH correction covers the eight feature-family × model
comparisons within one asset-period-horizon run. The complete ALPHA-005 grid
contains 12 such runs (96 predictive comparisons). The final report must
recompute BH across all 96 p-values; per-run q-values alone are insufficient
for suite-wide claims.

## Interpretation boundary

A candidate is interesting only if it improves on both momentum and flow
baselines, shows positive incremental predictive information, and survives
costs across assets, periods and horizons. A single positive cell is not
sufficient. This remains exploratory because the feature families were
developed before the ALPHA-005 grid was frozen.

## Reproducibility outputs

Each asset-period artifact contains three horizon subdirectories with:
- OOS predictions and the predictive report;
- paired comparisons versus momentum and flow;
- economic screens versus both baselines;
- input data SHA-256 and timestamp provenance.

Use the aggregation script to combine all 12 reports and apply the global
96-test BH correction.

## Artifact completeness gate

The aggregation command is deliberately fail-closed. It requires all 12
asset-period-horizon reports, each with the complete 4 feature-family × 2
model predictive grid (96 tests in total), finite p-values, a valid input
SHA-256 and matching horizon/execution-delay provenance. Each report must
also contain all 48 economic rows (4 families × 2 models × 2 baselines × 3
cost scenarios). Missing, duplicate or malformed rows stop aggregation;
they are never silently dropped from the correction family.

The aggregator writes a cell-level provenance manifest alongside the
row-level global q-values and economic summary. Cell-local q-values are
retained as diagnostics only; the global q-value is the relevant correction
for ALPHA-005-wide statements. The correction still covers only the frozen
ALPHA-005 grid, not unregistered researcher degrees of freedom.

## Dependence sensitivity

The H02 aggregator exports both global BH and BY q-values. BY is a
conservative adjustment for arbitrary dependence among tests, conditional on
valid marginal p-values. It should be reported alongside BH when comparing
related model families, assets and horizons. Neither adjustment captures
unregistered research decisions or repairs a misspecified null test.

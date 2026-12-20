# ALPHA-004 — H22 mechanism ablation

## Research question

Which part of H22, if any, explains its weak positive average IC at longer
holding periods: simple buy/sell separation, volatility-state interactions,
flow-tail interactions, or their full combination?

This is a nested mechanism ablation, not a new hypothesis suite. It uses the
same H21-H23 trade-derived feature builder and the same Ridge/walk-forward
evaluation machinery.

## Frozen family structure

| Family | Features beyond price baseline | Purpose |
|---|---|---|
| baseline | Momentum and realised volatility | Price-only reference |
| linear_flow | Signed OFI | Conventional flow reference |
| H22_symmetric_buy_sell | Buy flow and sell flow | Test asymmetric linear slopes |
| H22_volatility_interactions | Buy/sell flow plus high-volatility interactions | Isolate volatility conditioning |
| H22_tail_interactions | Buy/sell flow plus flow-tail interactions | Isolate tail conditioning |
| H22_full | Buy/sell flow plus both interaction groups | Full H22 specification |

Every family is evaluated on identical timestamps with the same fold-local
preprocessing and the same target. The model and feature definitions are
frozen across all eight asset-period-horizon cells.

## Frozen replication grid

- Assets: BTC/USDT and ETH/USDT.
- Periods: 1–7 August and 1–7 September 2026.
- Horizons: 5 and 10 event-time bars.
- Execution delay: one event-time bar.
- Holding period: equal to the forecast horizon, using overlapping equal-
  weight cohorts netted before costs.
- Five expanding walk-forward folds.
- Same optimistic, base and stressed cost assumptions as ALPHA-001–003.

## Coefficient diagnostics

For each H22 variant and each fold, the workflow records standardized Ridge
coefficients after fold-local median imputation and scaling. It reports
coefficient means, dispersion, and positive/negative sign fractions across
folds.

These diagnostics are descriptive. Correlated buy/sell and interaction
features can make individual coefficients unstable; coefficient sign
stability is not a causal effect or an independent significance test.

## Evaluation

Each cell report contains pooled OOS Spearman IC, block-bootstrap intervals,
circular-shift p-values and cell-local BH values across its six families.
Those cell-local values are descriptive only for the full eight-cell study.
The complete ALPHA-004 family contains 48 cell × feature-family comparisons;
run [the global inference aggregator](ALPHA_004_GLOBAL_INFERENCE.md) to
recompute BH once across all 48 p-values. Paired OOS IC differences are
computed against both the price-only baseline and linear-flow baseline on
matched timestamps and targets.

The economic screen separately reports gross/net returns, turnover, drawdown
and cost drag under all three cost scenarios. A positive gross result is not
a passing result if it fails net of costs.

## Decision boundary

Do not promote H22 based on one positive cell or one coefficient sign. A
mechanism is worth further study only if its incremental predictive effect is
directionally stable across assets, periods and horizons, and if the
coefficient diagnostics are interpretable rather than dominated by fold
instability.

This remains exploratory because the H22 family was designed after earlier
research iteration. The next genuinely confirmatory evaluation must use an
untouched period and a frozen family manifest.

## Outputs

Each asset-period-horizon cell writes:

- timestamped OOS predictions;
- full predictive and paired-comparison report;
- fold-level standardized coefficients;
- coefficient sign-stability summary;
- cost-sensitive economic screen;
- input data SHA-256 and timestamp provenance.

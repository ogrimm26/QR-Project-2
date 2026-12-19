# ALPHA-002 — Multi-asset and multi-period replication

## Objective

Test whether the ALPHA-001 BTC/USDT result is a one-week sample accident or
whether the H21-H23 flow-regime feature families show repeatable information
across assets and separated market periods.

This is a replication exercise, not a parameter-search exercise. The model,
bar width, horizon, execution delay, fold count, feature families and cost
scenarios remain fixed.

## Frozen replication grid

| Asset | Period A | Period B |
|---|---|---|
| BTC/USDT | 1–7 August 2026 | 1–7 September 2026 |
| ETH/USDT | 1–7 August 2026 | 1–7 September 2026 |

All dates are inclusive UTC dates. Each asset-period pair is evaluated
independently. Do not pool event-time bars across assets or periods.

## Frozen configuration

- 60-second non-empty event-time trade bars.
- One-event-bar forward holding horizon.
- One-event-bar execution delay.
- Five expanding walk-forward folds.
- Ridge model with fold-local median imputation and standardisation.
- Identical OOS timestamps across baseline, linear-flow, H21, H22 and H23.
- Optimistic, base and stressed cost scenarios from ALPHA-001.
- Sign-based positions with a 100,000 quote-currency capital assumption.
- The same strict screen-pass rule: positive net compounded return and
  outperformance versus the baseline under every cost scenario.

The forecast target is aligned to the delayed execution interval. No threshold,
smoothing, feature or model parameter is tuned on these replication periods.

## Interpretation

A replication is supportive only if the result is directionally consistent
across the independent periods and assets, and survives the same economic
screen. A single positive result among four cells is not sufficient. Report
every cell, including missing-data and failed runs.

The four runs remain exploratory because the family was designed after prior
research iteration. Even consistent results would require a frozen final
holdout, broader multiplicity accounting and independently calibrated
execution assumptions before confirmatory claims.

## Outputs

Each matrix cell uploads:

- timestamped OOS predictions;
- predictive research report;
- economic screen by family and cost scenario;
- data SHA-256, file size, row count and UTC timestamp bounds.

The workflow artifacts are separate so that no asset-period result silently
overwrites another.

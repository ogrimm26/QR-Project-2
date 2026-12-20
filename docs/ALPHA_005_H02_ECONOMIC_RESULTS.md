# ALPHA-005 — H02 entropy economics results

## Decision

**H02 did not produce an economically viable alpha candidate.** Across 12 asset-period-horizon runs and 96 predictive comparisons, no result survives the global BH correction. No model/family combination passes the economic screen against both momentum and signed-flow baselines, and no base-cost net return is positive.

The entropy-only Ridge forecast has negative IC in all 12 cells, while the entropy/flow interaction with gradient boosting is positive in 9/12 cells but has a mean IC close to zero. Neither pattern is statistically persuasive after global correction.

## Frozen grid

- BTC/USDT and ETH/USDT.
- 1–7 August and 1–7 September 2026.
- 1-, 5- and 10-bar horizons.
- One-bar execution delay and horizon-matched overlapping holding cohorts.
- Ridge and histogram gradient boosting.
- Momentum, signed-flow, entropy-only and entropy/flow-interaction families.
- Comparisons against both momentum and flow baselines.
- Three cost scenarios.

The target is execution-aligned: `log(close[t + 1 + h] / close[t + 1])`.

## Predictive results

The global correction covers all 96 family × model × asset-period-horizon tests.

**Global multiplicity result: 0 of 96 comparisons significant at q < 0.05.**

| Family | Model | Mean IC | Positive cells | Best global q |
|---|---|---:|---:|---:|
| Momentum | Ridge | 0.0045 | 9/12 | 0.672 |
| Momentum | Hist. gradient boosting | -0.0008 | 6/12 | 0.672 |
| Flow | Ridge | 0.0043 | 7/12 | 0.797 |
| Flow | Hist. gradient boosting | -0.0087 | 4/12 | 0.384 |
| Entropy | Ridge | -0.0284 | 0/12 | 0.624 |
| Entropy | Hist. gradient boosting | -0.0018 | 6/12 | 0.624 |
| Interaction | Ridge | -0.0110 | 3/12 | 0.797 |
| Interaction | Hist. gradient boosting | 0.0010 | 9/12 | 0.797 |

The most positive interaction-model signs are small and inconsistent in magnitude. The entropy-only Ridge result is consistently negative, but its global q-values do not support a reliable inverse-signal claim.

## Economic results

No model/family combination passes the screen against either baseline. All base-cost net returns are negative.

| Horizon | Mean base net return across models/families/cells | Mean turnover |
|---|---:|---:|
| 1 bar | -96.13% | 4,198 |
| 5 bars | -57.99% | 1,030 |
| 10 bars | -32.45% | 534 |

Longer holding periods reduce turnover and the size of losses, but do not turn H02 into a profitable strategy.

Mean base-cost economics by family/model:

| Family | Model | Mean net return | Mean turnover |
|---|---|---:|---:|
| Momentum | Ridge | -59.69% | 1,108 |
| Momentum | Hist. gradient boosting | -63.91% | 2,085 |
| Flow | Ridge | -64.05% | 1,667 |
| Flow | Hist. gradient boosting | -66.49% | 2,573 |
| Entropy | Ridge | -48.29% | 905 |
| Entropy | Hist. gradient boosting | -66.29% | 2,632 |
| Interaction | Ridge | -63.16% | 1,729 |
| Interaction | Hist. gradient boosting | -65.62% | 2,663 |

Entropy Ridge has the least negative mean net return, but it is negatively predictive in all cells and still loses money. The apparent relative improvement is not an alpha result.

## Interpretation

1. The entropy-only Ridge feature family is consistently anti-correlated with the target, but the effect is not globally significant.
2. The entropy/flow interaction with gradient boosting has positive IC in most cells, but the average effect is negligible and statistically weak.
3. Hist-gradient-boosting strategies have especially high turnover and severe cost drag.
4. The 10-bar horizon is less destructive than the one-bar horizon, but remains negative across the entire candidate set.
5. No candidate improves sufficiently on both momentum and flow while also producing positive net economics.

Do not promote H02 or invert its sign based on this sample. A direction reversal or selective-entry rule would be a new, post-selected strategy and would need a fresh untouched evaluation.

## Reproducibility

- Workflow run: [50527561157](https://github.com/ogrimm26/QR-Project-2/actions/runs/50527561157)
- Four asset-period artifacts each contain all three horizons.
- The global 96-test BH correction is reproducible with
  `python scripts/aggregate_h02_economic_runs.py --artifacts-dir <extracted-artifacts> --output-dir artifacts/h02_aggregate`.
- Protocol: [ALPHA-005 H02 economic protocol](ALPHA_005_H02_ECONOMIC_PROTOCOL.md)

## Dependence-robust sensitivity

The global BY correction across the same 96 predictive comparisons gives a
minimum adjusted q-value of **1.000** and 0/96 significant comparisons. The
BH result is already non-significant; BY adds a conservative sensitivity for
dependence across related model families, assets and horizons. It does not
repair any invalidity in the underlying circular-shift p-values.


# ALPHA-003 — Horizon sensitivity results

## Decision

**Longer holding cohorts reduce turnover, but do not produce deployable alpha.** Across eight asset-period-horizon cells (BTC/ETH, August/September 2026, 5/10 event-time bars), every family has negative base-cost net return. No standalone IC survives BH correction, and no family passes the economic screen.

H22 is the most interesting *research candidate* at longer horizons: it has positive IC in six of eight cells and positive gross return in four, including both September H10 cells. But its IC evidence is weak after multiplicity correction, it is not consistently better than baseline, and every net return remains negative. This is not a signal promotion.

## Experimental design

The eight cells use the frozen ALPHA-003 protocol:

- 5- and 10-bar forecast horizons;
- one-bar execution delay;
- overlapping equal-weight signal cohorts held for the forecast horizon;
- BTC/USDT and ETH/USDT;
- 1–7 August and 1–7 September 2026;
- identical feature families, baselines, five walk-forward folds and cost assumptions.

The multi-bar execution implementation is tested independently. Each forecast contributes 1/H of portfolio exposure for H bars; overlapping cohorts are netted before turnover and costs are applied.

## Aggregate results

| Family | Mean IC | Positive IC cells | BH q below 0.05 | Mean base net return | Mean turnover |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.0025 | 6/8 | 0/8 | -45.85% | 775 |
| Linear flow | 0.0009 | 5/8 | 0/8 | -47.54% | 821 |
| H21 | -0.0090 | 2/8 | 0/8 | -45.93% | 784 |
| H22 | 0.0094 | 6/8 | 0/8 | -46.28% | 825 |
| H23 | 0.0002 | 4/8 | 0/8 | -48.30% | 851 |

No family produced positive base-cost net returns in any cell.

## Suite-wide multiple-testing audit

The cell-level q-values above do not correct across the complete horizon
grid. A single BH correction across all eight cells and five reported series
covers 40 finite p-values: **0/40 survive q < 0.05**, and the minimum global
q-value is **0.960**. The raw p-value of 0.030 for H21 at BTC August H10
becomes q=0.960 across the full grid. H22's best global q-value is also 0.960.
See the [ALPHA-002/003 global inference audit](ALPHA_002_003_GLOBAL_INFERENCE.md)
for the complete table, provenance checks and reproduction command.

## H22 cell-level diagnostics

H22 is shown separately because it has the strongest average IC among the new families.

| Cell | Spearman IC | Shift p | BH q | Gross return | Base net return |
|---|---:|---:|---:|---:|---:|
| BTC Aug H5 | 0.0002 | 0.994 | 0.994 | -0.1% | -56.8% |
| BTC Aug H10 | -0.0299 | 0.242 | 0.557 | -3.4% | -31.5% |
| BTC Sep H5 | 0.0210 | 0.292 | 0.590 | 3.7% | -48.3% |
| BTC Sep H10 | 0.0377 | 0.118 | 0.590 | 4.8% | -26.6% |
| ETH Aug H5 | 0.0056 | 0.734 | 0.925 | -0.5% | -73.2% |
| ETH Aug H10 | -0.0203 | 0.390 | 0.975 | -2.7% | -39.0% |
| ETH Sep H5 | 0.0382 | 0.048 | 0.240 | 1.1% | -61.4% |
| ETH Sep H10 | 0.0222 | 0.368 | 0.812 | 1.9% | -33.5% |

ETH September H5 has an unadjusted shift-test p-value of 0.048, but the BH-adjusted q-value is 0.24. The H22 paired IC interval is positive in that cell and ETH September H10, but these are isolated comparisons within an eight-cell search and do not establish a repeatable effect.

## Holding-period effect

| Horizon | Mean base net return across families/cells | Mean turnover |
|---|---:|---:|
| 5 bars | -60.51% | 1,086 |
| 10 bars | -33.05% | 536 |

Ten-bar cohorts approximately halve turnover relative to five-bar cohorts and materially reduce the size of the simulated losses. However, all 10-bar family/cell net returns remain negative. The improvement is a strategy-mechanics effect, not evidence that the forecast has become profitable.

## Interpretation

1. Longer holding cohorts are economically less destructive than one-bar rebalancing, but still lose money under the stated cost model.
2. H22 deserves further mechanism-level investigation, not promotion. Its positive average IC is small, not BH-significant and not consistently incremental versus baseline.
3. H21 is particularly weak at the 10-bar horizon; ETH August H10 has a negative standalone IC with unadjusted p=0.030 and q=0.150.
4. H23 does not show a stable positive effect.
5. Cost assumptions remain stylised, so the exact loss magnitudes are not live-trading estimates. Nevertheless, no family approaches positive net economics even under the optimistic scenario.

## Next step

Do not add more model families yet. Investigate H22's asymmetry mechanism directly: separate buy-pressure and sell-pressure conditional effects, verify the effect with independent labels and alternative model specifications, and test whether the apparent September gross improvement is explained by a small number of large moves. Any new mechanism test should be pre-specified before using another untouched period.

## Reproducibility

- Workflow run: [50524725090](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524725090)
- All eight asset-period-horizon artifacts are attached to that run.
- The frozen design is documented in [ALPHA-003 horizon protocol](ALPHA_003_HORIZON_PROTOCOL.md).

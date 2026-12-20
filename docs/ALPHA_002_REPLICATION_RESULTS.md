# ALPHA-002 — Multi-asset and multi-period replication results

## Decision

**The replication did not identify a robust alpha candidate.** Across BTC/USDT and ETH/USDT in August and September 2026, no H21-H23 family produced statistically persuasive standalone predictive information, no family consistently improved on the baseline, and no family generated positive net returns under the frozen execution-cost scenarios.

The result is consistent with ALPHA-001: the current one-bar sign strategy is not economically viable. H21-H23 should remain exploratory feature hypotheses, not promoted trading signals.

## Replication grid and provenance

All runs use the frozen ALPHA-002 configuration: 60-second event-time bars, one-bar target horizon, one-bar execution delay, five expanding walk-forward folds, Ridge models, identical OOS timestamps per family, and the same three cost scenarios.

| Asset-period | Aggregate trades | Dataset SHA-256 |
|---|---:|---|
| BTC/USDT · 1–7 Aug 2026 | 3,344,871 | `aff8d4d0bae2f2ca07e64dfeb93aabd5bf7a36c910fad239f8a24581cf5c8f3a` |
| BTC/USDT · 1–7 Sep 2026 | 6,218,472 | `d22e3a3b45c7a0a65818f6359d424d555f2c29e7604ce3bbd948169ea5316a1c` |
| ETH/USDT · 1–7 Aug 2026 | 2,751,016 | `7811ed9a3c15975a0aefd7a2865adbb770595d590940971a3fb10ba301e148d2` |
| ETH/USDT · 1–7 Sep 2026 | 4,661,458 | `d55fb739e84e802d7eb98040147e700a63576d8f5438cc2121562bef376a62d8` |

Each cell produced approximately 10,080 event-time bars and 7,198 OOS observations per family. Data files were generated from the Binance Public Data Spot aggTrades archive and fingerprinted in each workflow artifact.

## Predictive information

| Asset-period | Baseline IC | H21 IC | H22 IC | H23 IC | Best candidate q-value |
|---|---:|---:|---:|---:|---:|
| BTC Aug | 0.0115 | 0.0166 | 0.0072 | 0.0087 | 0.5175 |
| BTC Sep | -0.0015 | -0.0114 | 0.0015 | -0.0138 | 0.8600 |
| ETH Aug | 0.0205 | 0.0163 | 0.0049 | 0.0018 | 0.1900 |
| ETH Sep | 0.0026 | 0.0042 | 0.0110 | -0.0097 | 0.8280 |

No BH-adjusted q-value is below 0.05. The block-bootstrap confidence intervals for all standalone IC estimates include zero. Positive IC signs are not stable enough to establish a repeatable effect: H21 is positive in three cells, H22 in all four but close to zero, and H23 in two.

### Suite-wide multiple-testing audit

The q-values in the cell table above are local to their individual runs.
Recomputing BH once across all four cells and all five reported series gives
20 finite p-values, no globally significant comparison, and a minimum global
q-value of 0.580. The full family-level summary and reproducible aggregator
are documented in the [ALPHA-002/003 global inference audit](ALPHA_002_003_GLOBAL_INFERENCE.md).

## Paired comparisons against the baseline

- H21: no positive paired improvement is consistent across the four cells; every paired interval includes zero.
- H22: no consistent paired improvement; it is significantly worse than baseline in ETH August.
- H23: no consistent paired improvement; it is significantly worse than baseline in ETH August.
- Linear flow: no consistent paired improvement over the baseline.

The small H23 paired improvement seen in ALPHA-001 does not replicate. Relative improvements in isolated cells should not be treated as alpha.

## Economic performance

Base-cost compounded net returns:

| Asset-period | Baseline | H21 | H22 | H23 | Linear flow |
|---|---:|---:|---:|---:|---:|
| BTC Aug | -94.6% | -95.7% | -99.0% | -99.1% | -94.8% |
| BTC Sep | -76.6% | -99.3% | -98.3% | -99.5% | -98.1% |
| ETH Aug | -98.5% | -99.9% | -100.0% | -100.0% | -99.9% |
| ETH Sep | -80.8% | -99.9% | -99.9% | -99.5% | -99.7% |

No candidate is positive net of costs in any cell. None consistently beats the baseline. The same conclusion holds under optimistic and stressed scenarios.

Mean total turnover across the four cells is approximately:

| Family | Mean turnover |
|---|---:|
| Baseline | 1,778 |
| Linear flow | 3,332 |
| H21 | 3,802 |
| H22 | 4,068 |
| H23 | 4,186 |

The candidate families generally turn over more than the baseline. This is a central economic weakness of the current sign-and-rebalance policy. Gross performance varies by cell, but the additional turnover and stylised execution costs erase it.

These net returns are diagnostics under the stated cost assumptions, not calibrated live-trading forecasts. The cost model is not yet venue- or order-type-calibrated.

## What this tells us

1. The H21-H23 features do not currently provide robust standalone one-bar directional alpha.
2. The H22 positive IC sign across all four cells is too small and statistically weak to promote.
3. The relative H23 result in ALPHA-001 does not replicate.
4. The current policy's turnover is excessive. A signal that only works before costs is not an economic alpha candidate.
5. The next research question should be whether longer holding periods and a pre-specified selective-entry policy can improve the signal-to-turnover ratio. That requires an execution simulator that explicitly supports multi-bar holding cohorts and targets aligned to those holding periods.

## Reproducibility

- Workflow run: [50524158626](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626)
- BTC August artifact: [alpha-002-btcusdt-aug2026](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626/artifacts/17324580477)
- BTC September artifact: [alpha-002-btcusdt-sep2026](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626/artifacts/17323224836)
- ETH August artifact: [alpha-002-ethusdt-aug2026](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626/artifacts/17324456168)
- ETH September artifact: [alpha-002-ethusdt-sep2026](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626/artifacts/17324088738)

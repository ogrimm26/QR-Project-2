# ALPHA-004 — H22 mechanism ablation results

## Decision

**No H22 component establishes a robust alpha mechanism.** The volatility-interaction variant has the strongest average IC among the nested H22 specifications, but no standalone result survives BH correction and its paired improvement versus the baseline changes sign across periods and assets. All variants remain negative net of the frozen cost scenarios.

The coefficient diagnostics show a recurring pattern—positive base buy/sell-flow coefficients and mostly negative high-volatility interaction coefficients—but the interaction signs are not invariant across assets. Treat this as a descriptive lead, not a causal finding.

## Multiple-testing scope

The q-values shown in the original per-cell tables are adjusted within each
cell's six model families. They are **not** adjusted across all eight cells.
The complete ALPHA-004 grid contains 48 predictive comparisons. Run the
[global inference audit](ALPHA_004_GLOBAL_INFERENCE.md) on all eight workflow
artifacts before making a family-wide significance statement. Until that
aggregation has been run, the tables below are descriptive per-cell results.

## Aggregate results

Eight cells were evaluated: BTC/USDT and ETH/USDT, August and September 2026, at 5- and 10-bar horizons. Each cell uses five expanding walk-forward folds and identical OOS timestamps across six nested families.

| Family | Mean IC | Positive IC cells | BH q below 0.05 | Mean base net return | Mean turnover |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.0025 | 6/8 | 0/8 | -45.85% | 775 |
| Linear flow | 0.0009 | 5/8 | 0/8 | -47.54% | 821 |
| H22 symmetric buy/sell | 0.0026 | 5/8 | 0/8 | -48.24% | 848 |
| H22 volatility interactions | 0.0094 | 6/8 | 0/8 | -45.66% | 810 |
| H22 tail interactions | 0.0004 | 5/8 | 0/8 | -48.81% | 862 |
| H22 full | 0.0094 | 6/8 | 0/8 | -46.28% | 825 |

The volatility-interaction and full H22 variants are effectively tied for best average IC (0.0094 versus 0.00935). Neither survives multiple-testing correction or produces positive net returns. The full specification adds tail interactions without a meaningful aggregate improvement.

## H22 full and volatility-interaction diagnostics

| Cell | H22 full IC | H22 full q | H22 volatility IC | H22 volatility q |
|---|---:|---:|---:|---:|
| BTC Aug H5 | 0.0002 | 0.996 | 0.0010 | 0.996 |
| BTC Aug H10 | -0.0299 | 0.378 | -0.0297 | 0.378 |
| BTC Sep H5 | 0.0210 | 0.422 | 0.0232 | 0.422 |
| BTC Sep H10 | 0.0377 | 0.480 | 0.0369 | 0.480 |
| ETH Aug H5 | 0.0056 | 0.770 | 0.0067 | 0.770 |
| ETH Aug H10 | -0.0203 | 0.996 | -0.0190 | 0.996 |
| ETH Sep H5 | 0.0382 | 0.300 | 0.0328 | 0.300 |
| ETH Sep H10 | 0.0222 | 0.754 | 0.0233 | 0.754 |

No standalone IC survives BH correction. The strongest isolated result is ETH September H5, where H22 full has an unadjusted shift p-value of 0.054 and q=0.30. It is not confirmatory evidence.

### Paired OOS comparisons

H22 full and H22 volatility interactions show positive paired IC differences versus baseline in ETH September H5/H10, but negative differences in ETH August and no consistent BTC improvement. In particular:

- H22 full, ETH September H5: paired delta +0.0297, 95% interval [0.0081, 0.0554].
- H22 full, ETH September H10: paired delta +0.0365, interval [0.0033, 0.0657].
- H22 full, ETH August H10: paired delta -0.0238, interval [-0.0509, -0.0023].
- H22 volatility interactions, ETH August H10: paired delta -0.0224, interval [-0.0498, -0.0006].
- H22 volatility interactions, ETH September H10: paired delta +0.0376, interval [0.0076, 0.0646].

The reversal between August and September is evidence of period dependence. These paired intervals are not adjusted across the full eight-cell mechanism search, so isolated positive cells must not be promoted.

## Coefficient stability

Across the eight cells, H22 full standardized Ridge coefficients show:

| Feature | Average positive-fold fraction | Cells with sign fraction at least 80% positive | Cells with sign fraction at least 80% negative |
|---|---:|---:|---:|
| buy_flow | 0.98 | 8/8 | 0/8 |
| sell_flow | 0.98 | 8/8 | 0/8 |
| buy_flow_high_vol | 0.18 | 1/8 | 6/8 |
| sell_flow_high_vol | 0.25 | 2/8 | 6/8 |
| buy_flow_tail | 0.68 | 4/8 | 1/8 |
| sell_flow_tail | 0.50 | 4/8 | 4/8 |

Base buy/sell flow coefficients are positive in nearly every fold. High-volatility interaction coefficients are mostly negative, but the sign pattern changes across assets and periods—especially for the sell-flow interaction in ETH September. Tail-interaction coefficients are less stable.

This is not a causal interpretation. Correlated features and Ridge regularisation can redistribute coefficient mass; standardized coefficient signs are descriptive only.

## Economic results

All H22 variants have negative base-cost net returns in every cell. The H22 volatility-interaction variant has a slightly better average net return than baseline (-45.66% versus -45.85%), but the difference is negligible and not consistently positive by cell. H22 full averages -46.28%, while symmetric and tail variants perform worse.

The sign-based cohort strategy still does not establish deployable alpha. Cost assumptions are stylised, but no variant approaches positive net economics.

## Interpretation and next step

1. The H22 volatility-interaction family is the only nested variant with a small positive average IC advantage, but the evidence is not statistically robust.
2. Tail interactions add complexity without a repeatable improvement.
3. The high-volatility interaction coefficient pattern is suggestive but not asset-invariant.
4. The positive paired results in ETH September are offset by negative results in ETH August and weak BTC evidence.
5. Do not add another H22 feature variant. The next meaningful test would use a genuinely new untouched period and a pre-specified, economically motivated hypothesis about the high-volatility sell-flow interaction.

## Reproducibility

- Workflow run: [50526323501](https://github.com/ogrimm26/QR-Project-2/actions/runs/50526323501)
- Eight per-cell artifacts, including predictions, coefficient stability, full fold coefficients and economic screens, are attached to that run.
- Protocol: [ALPHA-004 H22 mechanism ablation](ALPHA_004_H22_MECHANISM_PROTOCOL.md)

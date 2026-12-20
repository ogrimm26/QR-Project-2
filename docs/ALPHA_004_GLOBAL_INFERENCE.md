# ALPHA-004 global inference audit

## Why this aggregation exists

The original per-cell H22 reports apply Benjamini–Hochberg (BH) across the six
feature families inside each asset–period–horizon cell. That is useful as a
within-cell diagnostic, but it is not a correction across the full ALPHA-004
search grid. The eight cells together contain 48 family-level predictive
comparisons.

The new aggregator preserves the original cell-local q-values and computes a
second, global BH adjustment across all 48 p-values. Only
`global_bh_q_value` is appropriate for a claim that spans the complete
ALPHA-004 grid. A missing or non-finite p-value causes aggregation to fail
rather than silently reducing the correction family.

## Reproduction

Download and extract all eight `alpha-004-h22-*` artifacts from workflow run
[50526323501](https://github.com/ogrimm26/QR-Project-2/actions/runs/50526323501),
then run:

```bash
python scripts/aggregate_h22_mechanism.py \
  --artifacts-dir <extracted-artifacts-root> \
  --output-dir artifacts/h22_aggregate \
  --expected-reports 8
```

The aggregator requires eight completed `mechanism_report.json` files and
their matching `economic_screen.csv` files. It validates the six expected
families, cell uniqueness, target horizon and execution-delay provenance,
SHA-256 data fingerprints, and the full 48-row comparison grid.

## Outputs

- `predictive_results.csv`: all cell/family estimates, cell-local q-values,
  and global q-values.
- `predictive_summary.csv`: family-level aggregate diagnostics.
- `paired_comparisons.csv`: paired OOS comparisons against price-only and
  linear-flow baselines, retained as secondary diagnostics.
- `economic_results.csv` and `economic_summary.csv`: cell-level and
  family-level cost screens.
- `cell_manifest.csv`: cell identity, data fingerprints and time coverage.
- `aggregate_report.json`: completeness checks and correction-family size.

## Audited result

The eight workflow artifacts were retrieved and checked. All 48 expected
family-level rows and all 48 finite circular-shift p-values were present.
An independent recomputation of BH across the full 48-value set gives a
minimum global q-value of **0.928**, with **0/48** comparisons below 0.05.
The full table and interpretation are in
[ALPHA-004 global inference results](ALPHA_004_GLOBAL_INFERENCE_RESULTS.md).

The previously published cell-level q-values are not global q-values and
must not be used for grid-wide significance claims.

## Interpretation boundary

This correction covers only the ALPHA-004 artifacts supplied to the
aggregator. It does not correct for H22 variants or other research decisions
that were not registered in this grid, and it does not convert an exploratory
post-hoc ablation into confirmatory evidence. The cell-local q-values are
descriptive and must not be used for family-wide claims.

## Dependence sensitivity

The aggregator now reports both global BH and global BY q-values. BY uses the
harmonic dependence correction and controls FDR under arbitrary dependence,
assuming valid marginal p-values. The 48-test BY minimum is 1.000, so no H22
comparison survives this more conservative sensitivity either. The original
BH values remain useful for comparison with prior reporting; neither
adjustment repairs the stationarity assumptions of circular-shift p-values.

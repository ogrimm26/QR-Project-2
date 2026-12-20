# ALPHA-004 — global H22 inference results

## Decision

**No H22 family survives a single Benjamini–Hochberg correction across the
complete 48-comparison ALPHA-004 grid.** The smallest global adjusted
p-value is 0.928. The strongest unadjusted result is H22 full on ETH/USDT,
September 2026, five bars (IC 0.0382; circular-shift p=0.054); its globally
adjusted q-value is 0.928, not the cell-local q-value of 0.30 shown in the
original report.

This materially weakens any reading of the isolated ETH September result.
The original conclusion remains: H22 does not establish a robust predictive
mechanism or economically viable alpha.

## Complete correction family

All eight completed asset-period-horizon artifacts from workflow
[50526323501](https://github.com/ogrimm26/QR-Project-2/actions/runs/50526323501)
were retrieved and checked. Each contains all six expected families, giving
48 comparisons. All 48 circular-shift p-values are finite. One BH correction
was applied to the full set, not separately within each cell.

| Feature family | Mean OOS IC | Positive cells | Best global q | Mean global q |
|---|---:|---:|---:|---:|
| H22 full | 0.00935 | 6/8 | 0.928 | 0.942 |
| H22 volatility interactions | 0.00941 | 6/8 | 0.928 | 0.942 |
| H22 symmetric buy/sell | 0.00263 | 5/8 | 0.928 | 0.955 |
| H22 tail interactions | 0.00036 | 5/8 | 0.928 | 0.955 |
| Price-only baseline | 0.00254 | 6/8 | 0.928 | 0.955 |
| Linear-flow baseline | 0.00092 | 5/8 | 0.928 | 0.958 |

- Global correction family: 48 predictive comparisons.
- Finite circular-shift p-values: 48/48.
- Globally significant comparisons at q<0.05: **0/48**.
- Smallest raw p-value: 0.054.
- Global q-value range: 0.928–0.996.

The small average IC advantage for volatility interactions is descriptive
only. It does not survive the family-wide correction, is not consistent
enough across cells to establish a stable mechanism, and does not overcome
the negative cost-screen results.

## Data and artifact provenance

The eight workflow artifacts were retrieved from run 50526323501. Each
artifact archive has its own GitHub Actions artifact SHA-256 digest, and
each report includes the input trade-file SHA-256, row count, time coverage,
bar width, horizon and execution delay. The two horizons within each
asset-period pair correctly reuse the same input-file fingerprint.

The committed command reproduces the global correction from the complete
artifact set:

```bash
python scripts/aggregate_h22_mechanism.py \
  --artifacts-dir <extracted-artifacts-root> \
  --output-dir artifacts/h22_aggregate \
  --expected-reports 8
```

It writes the complete row-level q-values, paired comparisons, economic
screens, and cell manifest. The unit tests cover correction across multiple
cells, missing reports, missing economic artifacts and non-finite p-values.

## Interpretation

The prior cell-level q-values were valid only for each cell's six-family
subset. The family-wide result shows why the correction scope must match the
claim being made. H22 remains exploratory and post-hoc; even a surviving
global q-value would not, by itself, make this an independent confirmatory
test. A genuinely confirmatory follow-up would need a new untouched sample
and a frozen manifest registered before that sample is examined.

## Dependence-robust sensitivity

The 48-test BY correction gives a minimum adjusted q-value of **1.000** and
0/48 significant comparisons. This is more conservative than BH and is
included because the six mechanism families and eight asset-period-horizon
cells are not independent. BY controls FDR under arbitrary dependence if the
individual p-values are valid; the circular-shift test's stationarity
assumption remains a separate limitation.


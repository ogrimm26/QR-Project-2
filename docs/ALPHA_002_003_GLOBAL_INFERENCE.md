# ALPHA-002 / ALPHA-003 — suite-wide inference audit

## Decision

Neither study has a predictive result that survives a single Benjamini–Hochberg (BH)
correction across its complete asset-period-horizon grid. This strengthens the
existing negative interpretation: the positive signs and isolated cell-level
comparisons are not statistically persuasive at the study level.

| Study | Cells | Predictive tests | Finite p-values | Smallest raw p | Smallest global q | q < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| ALPHA-002 | 4 | 20 | 20/20 | 0.056 | 0.580 | 0/20 |
| ALPHA-003 | 8 | 40 | 40/40 | 0.030 | 0.960 | 0/40 |

The correction family includes all five reported series in every cell:
price-only baseline, linear flow, H21, H22 and H23. Baselines are retained in
the family because they are tested and reported alongside the candidate
features; excluding them after observing results would narrow the family
selectively.

## Family-level descriptive summary

The values below summarize the cell-level estimates after the global q-values
have been assigned. Best global q is the minimum adjusted p-value among a
family's cell-level tests; it is not a pooled family-level test.

### ALPHA-002 — one-bar replication

| Series | Mean IC | Positive cells | Best global q | Mean global q |
|---|---:|---:|---:|---:|
| Baseline | 0.00828 | 3/4 | 0.580 | 0.792 |
| Linear flow | 0.00667 | 3/4 | 0.580 | 0.792 |
| H21 | 0.00642 | 3/4 | 0.580 | 0.705 |
| H22 | 0.00616 | 4/4 | 0.732 | 0.871 |
| H23 | -0.00326 | 2/4 | 0.732 | 0.786 |

### ALPHA-003 — five- and ten-bar horizons

| Series | Mean IC | Positive cells | Best global q | Mean global q |
|---|---:|---:|---:|---:|
| Baseline | 0.00254 | 6/8 | 0.994 | 0.994 |
| Linear flow | 0.00092 | 5/8 | 0.994 | 0.994 |
| H21 | -0.00904 | 2/8 | 0.960 | 0.990 |
| H22 | 0.00935 | 6/8 | 0.960 | 0.990 |
| H23 | 0.00023 | 4/8 | 0.994 | 0.994 |

H22 retains the highest mean IC in ALPHA-003, but its minimum global q-value
is 0.960. The raw p-value of 0.030 belongs to an H21 ten-bar cell; after
correction across all 40 tests its q-value is 0.960. Neither observation
supports promotion or a direction change.

## Artifact audit and provenance

All original workflow artifacts were downloaded and inspected:

- [ALPHA-002 workflow run](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524158626):
  four asset-period archives, each containing one completed one-bar report.
- [ALPHA-003 workflow run](https://github.com/ogrimm26/QR-Project-2/actions/runs/50524725090):
  eight asset-period-horizon archives, four each at five and ten bars.

The audit verified:
- all 4/8 reports completed and had matching forecast-horizon and execution-delay
  provenance;
- all 20/40 p-values were finite and within [0, 1];
- each report contained exactly the five expected series;
- each economic screen contained all 15 series × cost-scenario rows;
- each study used four distinct input-data SHA-256 fingerprints, with the
  same fingerprint reused across horizons for the same asset-period in
  ALPHA-003.

The recomputation is reproducible after extracting the artifacts into
separate cell directories:

```bash
python scripts/audit_flow_grid_inference.py \
  --study alpha002 \
  --artifacts-dir <alpha002-extracted-artifacts> \
  --output-dir artifacts/alpha002_global_inference

python scripts/audit_flow_grid_inference.py \
  --study alpha003 \
  --artifacts-dir <alpha003-extracted-artifacts> \
  --output-dir artifacts/alpha003_global_inference
```

The script fails closed on incomplete report counts, horizon grids, missing
or duplicated series, non-finite p-values, invalid data fingerprints, or
incomplete economic screens. It exports row-level global q-values, family
summaries, economics and a provenance manifest.

## Interpretation boundary

These are retrospective, exploratory replications of already examined
hypothesis families. Global BH corrects the stated finite grids; it cannot
recover unregistered variants, alternative data cuts, discarded analyses,
or researcher decisions outside those grids. It also does not make these
studies independent confirmatory tests. A future confirmatory claim still
requires a new, untouched sample and a manifest registered before that
sample is examined.

## Dependence-robust sensitivity

The primary table reports BH-adjusted q-values. Because tests across related
families, assets and horizons are dependent, the aggregators also report
Benjamini–Yekutieli (BY) q-values, which control FDR under arbitrary dependence
when the individual p-values are valid. Recomputing BY across the same complete
families gives a minimum q-value of **1.000** for both ALPHA-002 (20 tests) and
ALPHA-003 (40 tests); no comparison survives. This is a deliberately
conservative dependence sensitivity, not a fix for invalid circular-shift
p-values or unregistered researcher choices.


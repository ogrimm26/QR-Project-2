# Confirmatory research registry

ALPHAFORGE distinguishes exploratory runs from confirmatory experiments.

- Exploratory runs may use the existing `register_run` API. They must remain labelled exploratory in interpretation and reporting.
- Confirmatory runs require an immutable family manifest created with `register_manifest`.
- Confirmatory ledger entries must use `register_confirmatory_run`, which verifies the manifest digest and requires a matching `family_id`.

## Example

Start from [the example manifest](templates/confirmatory_manifest.example.json), then replace every example value with the actual frozen protocol. The example is illustrative and is not a registered experiment.

```python
from pathlib import Path

from alphaforge.research_registry import register_manifest
from alphaforge.experiment_ledger import register_confirmatory_run

manifest_path = Path("research/families/FLOW-2026-001.json")
manifest = {
    # Complete fields from docs/templates/confirmatory_manifest.example.json
}
registration = register_manifest(manifest_path, manifest)

result = register_confirmatory_run(
    "research/experiments.sqlite",
    {"family_id": registration["family_id"], "hypothesis_id": "HXX"},
    {"primary_metric": 0.0},
    manifest_path=manifest_path,
)
```

The manifest is created exclusively: an existing family file is never overwritten. Its SHA-256 digest is embedded in the confirmatory ledger configuration. Loading a manifest recomputes and verifies that digest.

## Required manifest fields

| Field | Meaning |
|---|---|
| `family_id` | Stable identifier for the complete confirmatory search family |
| `registered_at` | Timezone-aware ISO-8601 registration timestamp |
| `protocol_version` | Version of the frozen research protocol |
| `hypotheses` | Explicit hypothesis statements |
| `universe` | Instruments, venues and inclusion rules |
| `sample` | Inclusive/exclusive sample boundaries as defined by the protocol |
| `frequency` | Observation frequency |
| `data_tier` | Required data capability and provenance tier |
| `target` | Target definition and horizon |
| `features` | Complete permitted feature set |
| `model_variants` | Complete permitted model search |
| `split` | Chronological validation and embargo design |
| `primary_endpoint` | One prespecified primary metric/comparison |
| `baselines` | Named benchmark models or strategies |
| `null_tests` | Prespecified null and placebo procedures |
| `cost_scenarios` | Base and stress execution assumptions |
| `promotion_criteria` | Decision rules fixed before evaluation |

This initial validator enforces the registration contract and immutable digest. It does not yet prove that an experiment implementation actually obeyed the declared universe, feature set, split, costs or model grid. That enforcement is a subsequent integration task; the manifest is an auditable protocol record, not a substitute for code-level leakage tests.

Changing a protocol after inspecting confirmatory results requires a new protocol version and family registration. Preserve the old manifest and results.

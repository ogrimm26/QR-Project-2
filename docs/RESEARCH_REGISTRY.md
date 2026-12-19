# Confirmatory research registry

ALPHAFORGE distinguishes exploratory runs from confirmatory experiments.

- Exploratory runs may use the existing `register_run` API. They must remain labelled exploratory in interpretation and reporting.
- Confirmatory runs require an immutable family manifest created with `register_manifest`.
- Confirmatory ledger entries must use `register_confirmatory_run`, which verifies the manifest digest and requires a matching `family_id`.

## Example

Start from [the example manifest](templates/confirmatory_manifest.example.json), replacing every illustrative value with the actual frozen protocol. The example is not itself a registered experiment.

The workflow has two layers:

1. Register the immutable family manifest. It defines the permitted research space.
2. Pre-register each exact configuration as a trial, append a `started` event before execution, then bind the resulting run to that trial.

```python
from pathlib import Path

from alphaforge.research_registry import register_manifest, load_manifest
from alphaforge.experiment_ledger import (
    preregister_trial, record_trial_event, register_confirmatory_run,
)

manifest_path = Path("research/families/FLOW-2026-001.json")
registration = register_manifest(manifest_path, manifest)
frozen_manifest = load_manifest(manifest_path)

run_config = {
    "family_id": registration["family_id"],
    "hypothesis_id": "HXX",
    "evidence_stage": "confirmatory",
    "manifest_hash": frozen_manifest["manifest_hash"],
}
trial = preregister_trial(
    "research/experiments.sqlite", "HXX", registration["family_id"],
    run_config, rationale="Mechanistic reason for this exact variant.",
    primary_metric="paired_oos_spearman_ic_vs_momentum",
)
record_trial_event("research/experiments.sqlite", trial["trial_id"], "started")

# Execute the frozen experiment only after the started event.
register_confirmatory_run(
    "research/experiments.sqlite", {"family_id": registration["family_id"],
                                    "hypothesis_id": "HXX"},
    {"primary_metric": 0.0}, manifest_path=manifest_path,
    trial_id=trial["trial_id"],
)
```

The trial binds an exact configuration hash. The confirmatory wrapper adds the verified family-manifest digest and evidence-stage label, then checks that the exact resulting configuration matches the preregistered trial. A run cannot be bound before the trial is started or if the registration timestamp is not earlier than the run timestamp.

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

The validator enforces the registration contract and immutable digest. Trial registration records the exact variant and its lifecycle. Neither mechanism alone proves that implementation obeyed the declared universe, feature set, split, costs or model grid; that requires code-level integration and leakage tests.

Changing a protocol after inspecting confirmatory results requires a new protocol version and family registration. Preserve the old manifest and results.

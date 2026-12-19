# Reproducible experiment artifacts

The artifact store writes a self-contained, hash-verifiable run directory. It is deliberately separate from the SQLite ledger: the ledger indexes a run, while the artifact directory preserves the inputs and outputs needed to inspect or reconstruct it.

## Required provenance

Every artifact bundle records:
- the exact code commit;
- software environment;
- input-data fingerprints;
- feature schema;
- fold train/test timestamp boundaries;
- execution assumptions;
- frozen configuration, predictions and metrics.

Prediction rows must include `timestamp`, `prediction`, `target` and `fold`. Non-finite scalar metrics are represented as JSON `null`, not non-standard NaN tokens.

## Example

```python
from alphaforge.artifact_store import write_run_artifact, verify_run_artifact

manifest = write_run_artifact(
    "research/artifacts/HXX-run-001",
    config={"hypothesis_id": "HXX", "horizon": 5},
    metadata={
        "git_commit": "full-git-sha",
        "environment": {"python": "3.11", "numpy": "installed-version"},
        "data_fingerprints": {"trades.parquet": "sha256:..."},
        "feature_schema": ["ofi", "sign_entropy"],
        "fold_timestamps": [
            {"fold": 1, "train_start": "...", "train_end": "...",
             "test_start": "...", "test_end": "..."}
        ],
        "execution_assumptions": {"fee_bps": 5, "delay_bars": 1},
    },
    predictions=[
        {"timestamp": "...", "prediction": 0.01, "target": 0.008, "fold": 1}
    ],
    metrics={"spearman_ic": 0.12},
)

verified = verify_run_artifact("research/artifacts/HXX-run-001")
```

The destination must not already exist. The writer never overwrites an earlier run. The artifact manifest contains SHA-256 digests and byte sizes for the config, metadata, metrics and predictions files. Verification detects missing, truncated or modified files.

## Important limitation

Hash verification establishes integrity relative to the saved manifest; it does not prove that the source data were correct, that the code was leakage-free, or that the declared protocol was followed. Those remain separate scientific and implementation checks. Artifact generation is currently a library capability and is not yet wired into every dashboard registration action.

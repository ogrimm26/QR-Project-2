from __future__ import annotations

import pytest
import pandas as pd

from alphaforge.artifact_store import verify_run_artifact, write_run_artifact


def valid_inputs():
    return {
        "config": {"hypothesis_id": "HXX", "horizon": 5},
        "metadata": {
            "git_commit": "abc123",
            "environment": {"python": "3.11"},
            "data_fingerprints": {"trades.csv": "sha256:abc"},
            "feature_schema": ["ofi", "entropy"],
            "fold_timestamps": [{"fold": 1, "train_end": "2025-01-01",
                                 "test_start": "2025-01-02"}],
            "execution_assumptions": {"fee_bps": 5, "delay_bars": 1},
        },
        "predictions": [
            {"timestamp": "2025-01-02T00:00:00Z", "prediction": 0.1,
             "target": 0.08, "fold": 1},
            {"timestamp": "2025-01-02T00:01:00Z", "prediction": -0.1,
             "target": -0.04, "fold": 1},
        ],
        "metrics": {"spearman_ic": 0.5},
    }


def test_artifact_bundle_round_trips_and_verifies(tmp_path):
    output = tmp_path / "runs" / "run-001"
    manifest = write_run_artifact(output, **valid_inputs())
    verified = verify_run_artifact(output)

    assert manifest["files"] == verified["files"]
    assert {"config.json", "metadata.json", "metrics.json",
            "predictions.csv"}.issubset(verified["files"])


def test_artifact_directory_is_never_overwritten(tmp_path):
    output = tmp_path / "run-001"
    inputs = valid_inputs()
    write_run_artifact(output, **inputs)
    with pytest.raises(FileExistsError):
        write_run_artifact(output, **inputs)


def test_missing_provenance_is_rejected(tmp_path):
    inputs = valid_inputs()
    del inputs["metadata"]["data_fingerprints"]
    with pytest.raises(ValueError, match="data_fingerprints"):
        write_run_artifact(tmp_path / "run", **inputs)


def test_tampered_artifact_is_detected(tmp_path):
    output = tmp_path / "run-001"
    write_run_artifact(output, **valid_inputs())
    metrics_path = output / "metrics.json"
    original = metrics_path.read_text(encoding="utf-8")
    metrics_path.write_text(original.replace("0.5", "0.9"),
                            encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_run_artifact(output)



def test_non_finite_metrics_are_serialized_as_json_null(tmp_path):
    import json
    import math

    inputs = valid_inputs()
    inputs["metrics"]["optional_metric"] = math.nan
    output = tmp_path / "run-nan"
    write_run_artifact(output, **inputs)
    payload = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert payload["optional_metric"] is None
    verify_run_artifact(output)



def test_artifact_writer_accepts_prediction_dataframe(tmp_path):
    inputs = valid_inputs()
    inputs["predictions"] = pd.DataFrame(inputs["predictions"])
    output = tmp_path / "dataframe-run"
    write_run_artifact(output, **inputs)
    verify_run_artifact(output)


def test_artifact_verifier_rejects_path_traversal(tmp_path):
    import json

    output = tmp_path / "run"
    write_run_artifact(output, **valid_inputs())
    manifest_path = output / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["../outside"] = {"sha256": "bad", "bytes": 1}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid artifact filename"):
        verify_run_artifact(output)

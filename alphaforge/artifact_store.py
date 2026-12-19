"""Portable, hash-verifiable experiment artifact bundles."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARTIFACT_SCHEMA_VERSION = 1
_REQUIRED_METADATA = {
    "git_commit",
    "environment",
    "data_fingerprints",
    "feature_schema",
    "fold_timestamps",
    "execution_assumptions",
}


def _json_default(value: Any) -> Any:
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"unsupported artifact value: {type(value).__name__}")


def _json_safe(value: Any) -> Any:
    """Convert scientific scalar values and non-finite floats to strict JSON."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), sort_keys=True, indent=2, allow_nan=False,
                   default=_json_default) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_artifact(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
    predictions: Iterable[Mapping[str, Any]],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Write a new immutable run directory and return its artifact manifest.

    Required metadata deliberately separates code, environment, input data,
    feature schema, fold boundaries and execution assumptions.
    """
    if not isinstance(config, Mapping) or not config:
        raise ValueError("config must be a non-empty mapping")
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")

    missing = sorted(_REQUIRED_METADATA.difference(metadata))
    if missing:
        raise ValueError(f"metadata missing required fields: {', '.join(missing)}")
    if not isinstance(metadata["git_commit"], str) or not metadata["git_commit"].strip():
        raise ValueError("metadata git_commit must be a non-empty string")
    for field in ("environment", "data_fingerprints", "execution_assumptions"):
        if not isinstance(metadata[field], Mapping) or not metadata[field]:
            raise ValueError(f"metadata {field} must be a non-empty mapping")
    for field in ("feature_schema", "fold_timestamps"):
        if not isinstance(metadata[field], list) or not metadata[field]:
            raise ValueError(f"metadata {field} must be a non-empty list")

    if hasattr(predictions, "to_dict") and callable(predictions.to_dict):
        rows = predictions.to_dict(orient="records")
    else:
        rows = [dict(row) for row in predictions]
    if not rows:
        raise ValueError("predictions must contain at least one row")
    if any(not isinstance(row, dict) or not row for row in rows):
        raise ValueError("each prediction row must be a non-empty mapping")
    required_prediction_fields = {"timestamp", "prediction", "target", "fold"}
    missing_prediction_fields = required_prediction_fields.difference(rows[0])
    if missing_prediction_fields:
        raise ValueError(
            "prediction rows missing required fields: "
            + ", ".join(sorted(missing_prediction_fields))
        )
    for row_index, row in enumerate(rows):
        missing = required_prediction_fields.difference(row)
        if missing:
            raise ValueError(
                f"prediction row {row_index} missing required fields: "
                + ", ".join(sorted(missing))
            )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    destination = Path(output_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)

    try:
        _write_json(destination / "config.json", dict(config))
        _write_json(destination / "metadata.json", dict(metadata))
        _write_json(destination / "metrics.json", dict(metrics))
        with (destination / "predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(_json_safe(value), sort_keys=True, default=_json_default)
                    if isinstance(value, (dict, list, tuple)) else _json_safe(value)
                    for key, value in row.items()
                })

        files = {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in sorted(destination.iterdir())
            if path.is_file()
        }
        artifact_manifest = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": files,
        }
        _write_json(destination / "artifact_manifest.json", artifact_manifest)
        return artifact_manifest
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def verify_run_artifact(artifact_dir: str | Path) -> dict[str, Any]:
    """Verify every file recorded in an artifact bundle's manifest."""
    directory = Path(artifact_dir)
    manifest_path = directory / "artifact_manifest.json"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported artifact schema version")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("artifact manifest has no file inventory")

    for filename, expected in files.items():
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError(f"invalid artifact filename: {filename}")
        path = directory / filename
        if path.is_symlink():
            raise ValueError(f"artifact file must not be a symlink: {filename}")
        if not path.is_file():
            raise ValueError(f"artifact file missing: {filename}")
        if path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"artifact size mismatch: {filename}")
        if _sha256(path) != expected.get("sha256"):
            raise ValueError(f"artifact hash mismatch: {filename}")
    return manifest

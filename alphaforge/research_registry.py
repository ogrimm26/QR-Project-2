"""Pre-registration contracts for confirmatory ALPHAFORGE experiments.

Exploratory work remains unrestricted. Confirmatory work must carry a complete,
immutable family manifest so the search space and decision rules are auditable.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA_VERSION = 1

_REQUIRED_FIELDS = {
    "family_id",
    "registered_at",
    "protocol_version",
    "hypotheses",
    "universe",
    "sample",
    "frequency",
    "data_tier",
    "target",
    "features",
    "model_variants",
    "split",
    "primary_endpoint",
    "baselines",
    "null_tests",
    "cost_scenarios",
    "promotion_criteria",
}


def _canonical_json(value: Any) -> str:
    """Serialize a manifest deterministically and reject non-standard NaN values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def manifest_hash(manifest: dict[str, Any]) -> str:
    """Return the stable SHA-256 digest of a validated manifest payload."""
    validate_manifest(manifest)
    payload = dict(manifest)
    payload.pop("manifest_hash", None)
    payload.pop("schema_version", None)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate required registration fields and basic semantic constraints."""
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary")

    missing = sorted(_REQUIRED_FIELDS.difference(manifest))
    if missing:
        raise ValueError(f"manifest missing required fields: {', '.join(missing)}")

    for field in ("family_id", "protocol_version", "frequency", "data_tier",
                  "primary_endpoint"):
        value = manifest[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", manifest["family_id"]):
        raise ValueError("family_id may contain only letters, numbers, dot, underscore and hyphen")

    try:
        registered_at = datetime.fromisoformat(
            str(manifest["registered_at"]).replace("Z", "+00:00")
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("registered_at must be an ISO-8601 timestamp") from exc
    if registered_at.tzinfo is None:
        raise ValueError("registered_at must include a timezone")

    for field in ("hypotheses", "features", "model_variants", "baselines",
                  "null_tests", "cost_scenarios", "promotion_criteria"):
        value = manifest[field]
        if not isinstance(value, list) or not value:
            raise ValueError(f"{field} must be a non-empty list")

    for field in ("universe", "sample", "target", "split"):
        if not isinstance(manifest[field], dict) or not manifest[field]:
            raise ValueError(f"{field} must be a non-empty dictionary")

    sample = manifest["sample"]
    if not {"start", "end"}.issubset(sample):
        raise ValueError("sample must define start and end")
    try:
        start = datetime.fromisoformat(str(sample["start"]).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(sample["end"]).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("sample start/end must be ISO-8601 timestamps") from exc
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("sample start/end must include timezones")
    if start >= end:
        raise ValueError("sample start must precede sample end")

    if manifest.get("status", "confirmatory") != "confirmatory":
        raise ValueError("only confirmatory manifests can be registered here")


def register_manifest(path: str | Path, manifest: dict[str, Any]) -> dict[str, str]:
    """Create a new immutable JSON manifest; never overwrite an existing family."""
    validate_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(manifest)
    digest = manifest_hash(payload)
    if "manifest_hash" in payload and payload["manifest_hash"] != digest:
        raise ValueError("provided manifest_hash does not match manifest contents")
    payload["schema_version"] = MANIFEST_SCHEMA_VERSION
    payload["manifest_hash"] = digest
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"

    try:
        with destination.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    except FileExistsError as exc:
        raise FileExistsError(
            f"manifest already exists and is immutable: {destination}"
        ) from exc

    return {"family_id": payload["family_id"], "manifest_hash": digest,
            "path": str(destination)}


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and verify a registered manifest, including its content digest."""
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    validate_manifest(payload)
    expected = payload.get("manifest_hash")
    if not isinstance(expected, str) or expected != manifest_hash(payload):
        raise ValueError("manifest hash verification failed")
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema version")
    return payload

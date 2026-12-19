"""Append-only experiment provenance ledger backed by SQLite."""
from __future__ import annotations

import hashlib
import math
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaforge.falsification import benjamini_hochberg
from alphaforge.research_registry import load_manifest


SCHEMA_VERSION = 1


def _json_safe(value: Any) -> Any:
    """Convert common scientific Python values to strict, portable JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _canonical_json(value: Any) -> str:
    """Serialize configuration/results deterministically with strict JSON semantics."""
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def configuration_hash(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 identity for an immutable experiment configuration."""
    return hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()


def initialise_ledger(path: str | Path) -> None:
    """Create the ledger schema and append-only protections if absent."""
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS configurations (
                config_hash TEXT PRIMARY KEY,
                schema_version INTEGER NOT NULL,
                config_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                config_hash TEXT NOT NULL REFERENCES configurations(config_hash),
                created_at TEXT NOT NULL,
                git_commit TEXT,
                status TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                artifacts_json TEXT NOT NULL,
                notes TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runs_config_hash ON runs(config_hash);
            CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
            CREATE TRIGGER IF NOT EXISTS configurations_no_update
            BEFORE UPDATE ON configurations BEGIN
                SELECT RAISE(ABORT, 'configurations are immutable');
            END;
            CREATE TRIGGER IF NOT EXISTS configurations_no_delete
            BEFORE DELETE ON configurations BEGIN
                SELECT RAISE(ABORT, 'configurations are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS runs_no_update
            BEFORE UPDATE ON runs BEGIN
                SELECT RAISE(ABORT, 'runs are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS runs_no_delete
            BEFORE DELETE ON runs BEGIN
                SELECT RAISE(ABORT, 'runs are append-only');
            END;
            """
        )


def register_run(
    path: str | Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    *,
    status: str = "completed",
    git_commit: str | None = None,
    artifacts: dict[str, Any] | None = None,
    notes: str = "",
    created_at: str | None = None,
) -> dict[str, str]:
    """Register a run; identical configurations share identity but never overwrite runs."""
    if not isinstance(config, dict) or not config:
        raise ValueError("config must be a non-empty dictionary")
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")
    if not status.strip():
        raise ValueError("status must be non-empty")
    config_json = _canonical_json(config)
    metrics_json = _canonical_json(metrics)
    artifacts_json = _canonical_json(artifacts or {})
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    run_id = str(uuid.uuid4())
    initialise_ledger(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO configurations
               (config_hash, schema_version, config_json, created_at)
               VALUES (?, ?, ?, ?)""",
            (config_hash, SCHEMA_VERSION, config_json, timestamp),
        )
        connection.execute(
            """INSERT INTO runs
               (run_id, config_hash, created_at, git_commit, status,
                metrics_json, artifacts_json, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, config_hash, timestamp, git_commit, status,
             metrics_json, artifacts_json, notes),
        )
    return {"run_id": run_id, "config_hash": config_hash}


def list_runs(path: str | Path, *, limit: int | None = 100) -> list[dict[str, Any]]:
    """Return newest runs with decoded configuration and metric payloads."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    initialise_ledger(path)
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        query = """SELECT runs.*, configurations.config_json
                   FROM runs JOIN configurations USING (config_hash)
                   ORDER BY runs.created_at DESC, runs.rowid DESC"""
        if limit is not None:
            query += " LIMIT ?"
            rows = connection.execute(query, (limit,)).fetchall()
        else:
            rows = connection.execute(query).fetchall()
    return [
        {
            "run_id": row["run_id"],
            "config_hash": row["config_hash"],
            "created_at": row["created_at"],
            "git_commit": row["git_commit"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "artifacts": json.loads(row["artifacts_json"]),
            "notes": row["notes"],
        }
        for row in rows
    ]



def ledger_test_results(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Recompute BH q-values across every p-value-bearing result in the ledger.

    This is a read-only family-wide view: stored run records remain immutable.
    Only runs that have actually been registered are included in the family.
    """
    records = []
    for run in list_runs(path, limit=limit):
        results = run["metrics"].get("results", [])
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict):
                continue
            p_value = result.get("shift_test_p", result.get("p_value"))
            if p_value is None:
                continue
            records.append({
                "run_id": run["run_id"],
                "config_hash": run["config_hash"],
                "hypothesis_id": run["config"].get("hypothesis_id", "unspecified"),
                "family": result.get("family", "unspecified"),
                "model": result.get("model", "unspecified"),
                "p_value": float(p_value),
            })
    adjusted = benjamini_hochberg([record["p_value"] for record in records])
    for record, q_value in zip(records, adjusted):
        record["ledger_bh_q_value"] = float(q_value)
    return records



def register_confirmatory_run(
    path: str | Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    *,
    manifest_path: str | Path,
    git_commit: str | None = None,
    artifacts: dict[str, Any] | None = None,
    notes: str = "",
    created_at: str | None = None,
) -> dict[str, str]:
    """Register a confirmatory result only when its immutable family manifest verifies.

    The manifest binds the run to a predeclared family. The caller must include
    the matching family_id in config; exploratory runs should continue to use
    register_run and must not be described as confirmatory.
    """
    manifest = load_manifest(manifest_path)
    family_id = config.get("family_id")
    if family_id != manifest["family_id"]:
        raise ValueError("config family_id does not match registered manifest")
    confirmatory_config = dict(config)
    confirmatory_config["evidence_stage"] = "confirmatory"
    confirmatory_config["manifest_hash"] = manifest["manifest_hash"]
    return register_run(
        path, confirmatory_config, metrics, status="confirmatory",
        git_commit=git_commit, artifacts=artifacts, notes=notes,
        created_at=created_at,
    )

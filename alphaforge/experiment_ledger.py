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

from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli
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
            CREATE TABLE IF NOT EXISTS trial_registry (
                trial_id TEXT PRIMARY KEY, hypothesis_id TEXT NOT NULL,
                family_id TEXT NOT NULL,
                config_hash TEXT NOT NULL REFERENCES configurations(config_hash),
                preregistered_at TEXT NOT NULL, rationale TEXT NOT NULL,
                primary_metric TEXT NOT NULL, direction TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trial_events (
                event_id TEXT PRIMARY KEY,
                trial_id TEXT NOT NULL REFERENCES trial_registry(trial_id),
                event_type TEXT NOT NULL, occurred_at TEXT NOT NULL,
                run_id TEXT, details_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trial_registry_family ON trial_registry(family_id);
            CREATE INDEX IF NOT EXISTS idx_trial_events_trial ON trial_events(trial_id);
            CREATE TRIGGER IF NOT EXISTS trial_registry_no_update
            BEFORE UPDATE ON trial_registry BEGIN
                SELECT RAISE(ABORT, 'trial registry is immutable');
            END;
            CREATE TRIGGER IF NOT EXISTS trial_registry_no_delete
            BEFORE DELETE ON trial_registry BEGIN
                SELECT RAISE(ABORT, 'trial registry is append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS trial_events_no_update
            BEFORE UPDATE ON trial_events BEGIN
                SELECT RAISE(ABORT, 'trial events are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS trial_events_no_delete
            BEFORE DELETE ON trial_events BEGIN
                SELECT RAISE(ABORT, 'trial events are append-only');
            END;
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
    trial_id: str | None = None,
) -> dict[str, str]:
    """Register a run; optionally bind it to an immutable preregistered trial."""
    if not isinstance(config, dict) or not config:
        raise ValueError("config must be a non-empty dictionary")
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")
    if not status.strip():
        raise ValueError("status must be non-empty")
    stored_config = dict(config)
    stored_config.setdefault("evidence_stage", "exploratory")
    config_json = _canonical_json(stored_config)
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
        if trial_id is not None:
            trial = connection.execute(
                "SELECT config_hash FROM trial_registry WHERE trial_id = ?",
                (trial_id,),
            ).fetchone()
            if trial is None:
                raise KeyError(f"unknown preregistered trial: {trial_id}")
            if trial[0] != config_hash:
                raise ValueError("run configuration does not match preregistered trial")
            registered_at = connection.execute(
                "SELECT preregistered_at FROM trial_registry WHERE trial_id = ?",
                (trial_id,),
            ).fetchone()[0]
            try:
                registration_time = datetime.fromisoformat(
                    registered_at.replace("Z", "+00:00")
                )
                run_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("trial and run timestamps must be ISO-8601") from exc
            if registration_time.tzinfo is None or run_time.tzinfo is None:
                raise ValueError("trial and run timestamps must include timezones")
            if registration_time >= run_time:
                raise ValueError("trial must be preregistered before the run")
            latest_event = connection.execute(
                """SELECT event_type, occurred_at FROM trial_events
                   WHERE trial_id = ? ORDER BY occurred_at DESC, rowid DESC LIMIT 1""",
                (trial_id,),
            ).fetchone()
            if latest_event is None or latest_event[0] != "started":
                raise ValueError("append a started event before registering the run")
            started_at = datetime.fromisoformat(
                latest_event[1].replace("Z", "+00:00")
            )
            if started_at.tzinfo is None:
                raise ValueError("trial started timestamp must include a timezone")
            if not registration_time < started_at < run_time:
                raise ValueError("started event must fall between preregistration and run")
            _append_trial_event(
                connection, trial_id, "run_registered", timestamp,
                run_id=run_id, details={"status": status},
            )
    return {"run_id": run_id, "config_hash": config_hash}



def _append_trial_event(connection, trial_id, event_type, occurred_at, *,
                        run_id=None, details=None) -> None:
    connection.execute(
        """INSERT INTO trial_events
           (event_id, trial_id, event_type, occurred_at, run_id, details_json)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (str(uuid.uuid4()), trial_id, event_type, occurred_at, run_id,
         _canonical_json(details or {})),
    )


def preregister_trial(path, hypothesis_id, family_id, config, *, rationale,
                      primary_metric, direction="two-sided",
                      preregistered_at=None) -> dict[str, str]:
    """Freeze one exact variant before execution; repeated specs remain distinct trials."""
    if not isinstance(hypothesis_id, str) or not hypothesis_id.strip():
        raise ValueError("hypothesis_id must be a non-empty string")
    if not isinstance(family_id, str) or not family_id.strip():
        raise ValueError("family_id must be a non-empty string")
    if not isinstance(config, dict) or not config:
        raise ValueError("config must be a non-empty dictionary")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("rationale must be a non-empty string")
    if not isinstance(primary_metric, str) or not primary_metric.strip():
        raise ValueError("primary_metric must be a non-empty string")
    if direction not in {"greater", "less", "two-sided"}:
        raise ValueError("direction must be greater, less or two-sided")
    frozen = dict(config)
    if frozen.get("hypothesis_id", hypothesis_id) != hypothesis_id:
        raise ValueError("config hypothesis_id conflicts with hypothesis_id")
    frozen["hypothesis_id"] = hypothesis_id
    frozen.setdefault("evidence_stage", "exploratory")
    config_json = _canonical_json(frozen)
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    timestamp = preregistered_at or datetime.now(timezone.utc).isoformat()
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("preregistered_at must be an ISO-8601 timestamp") from exc
    if parsed_timestamp.tzinfo is None:
        raise ValueError("preregistered_at must include a timezone")
    trial_id = str(uuid.uuid4())
    initialise_ledger(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO configurations
               (config_hash, schema_version, config_json, created_at)
               VALUES (?, ?, ?, ?)""",
            (config_hash, SCHEMA_VERSION, config_json, timestamp),
        )
        connection.execute(
            """INSERT INTO trial_registry
               (trial_id, hypothesis_id, family_id, config_hash, preregistered_at,
                rationale, primary_metric, direction)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (trial_id, hypothesis_id, family_id, config_hash, timestamp,
             rationale, primary_metric, direction),
        )
        _append_trial_event(connection, trial_id, "preregistered", timestamp)
    return {"trial_id": trial_id, "config_hash": config_hash}


def record_trial_event(path, trial_id, event_type, *, details=None,
                       occurred_at=None) -> str:
    """Append a started, failed, abandoned or excluded event to a known trial."""
    allowed = {"started", "failed", "abandoned", "excluded"}
    if event_type not in allowed:
        raise ValueError(f"event_type must be one of {sorted(allowed)}")
    if details is not None and not isinstance(details, dict):
        raise TypeError("details must be a dictionary")
    timestamp = occurred_at or datetime.now(timezone.utc).isoformat()
    initialise_ledger(path)
    try:
        event_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("occurred_at must be an ISO-8601 timestamp") from exc
    if event_time.tzinfo is None:
        raise ValueError("occurred_at must include a timezone")
    with sqlite3.connect(path) as connection:
        trial = connection.execute(
            "SELECT preregistered_at FROM trial_registry WHERE trial_id = ?",
            (trial_id,),
        ).fetchone()
        if trial is None:
            raise KeyError(f"unknown preregistered trial: {trial_id}")
        registered_time = datetime.fromisoformat(trial[0].replace("Z", "+00:00"))
        latest = connection.execute(
            """SELECT occurred_at FROM trial_events
               WHERE trial_id = ? ORDER BY occurred_at DESC, rowid DESC LIMIT 1""",
            (trial_id,),
        ).fetchone()
        if registered_time >= event_time:
            raise ValueError("trial event must occur after preregistration")
        if latest is not None:
            previous_time = datetime.fromisoformat(latest[0].replace("Z", "+00:00"))
            if previous_time >= event_time:
                raise ValueError("trial events must be appended in chronological order")
        _append_trial_event(connection, trial_id, event_type, timestamp, details=details)
    return trial_id


def list_trials(path: str | Path) -> list[dict[str, Any]]:
    """List every preregistered variant and its complete append-only event history."""
    initialise_ledger(path)
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        trials = connection.execute(
            """SELECT trial_registry.*, configurations.config_json
               FROM trial_registry JOIN configurations USING (config_hash)
               ORDER BY trial_registry.preregistered_at, trial_registry.rowid"""
        ).fetchall()
        events = connection.execute(
            "SELECT * FROM trial_events ORDER BY occurred_at, rowid"
        ).fetchall()
    grouped = {}
    for event in events:
        grouped.setdefault(event["trial_id"], []).append({
            "event_id": event["event_id"], "event_type": event["event_type"],
            "occurred_at": event["occurred_at"], "run_id": event["run_id"],
            "details": json.loads(event["details_json"]),
        })
    return [{
        "trial_id": row["trial_id"], "hypothesis_id": row["hypothesis_id"],
        "family_id": row["family_id"], "config_hash": row["config_hash"],
        "config": json.loads(row["config_json"]),
        "preregistered_at": row["preregistered_at"],
        "rationale": row["rationale"], "primary_metric": row["primary_metric"],
        "direction": row["direction"], "events": grouped.get(row["trial_id"], []),
        "latest_event": grouped[row["trial_id"]][-1]["event_type"]
            if grouped.get(row["trial_id"]) else "preregistered",
    } for row in trials]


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




def trial_search_summary(path: str | Path) -> dict[str, Any]:
    """Summarize the complete preregistered search history, including failures."""
    trials = list_trials(path)
    runs = list_runs(path, limit=None)
    linked_run_ids = {
        event["run_id"] for trial in trials for event in trial["events"]
        if event["run_id"] is not None
    }
    by_family: dict[str, dict[str, Any]] = {}
    event_counts: dict[str, int] = {}
    for trial in trials:
        family = by_family.setdefault(
            trial["family_id"],
            {"family_id": trial["family_id"], "trial_count": 0,
             "latest_event_counts": {}, "hypotheses": set()},
        )
        family["trial_count"] += 1
        family["hypotheses"].add(trial["hypothesis_id"])
        latest = trial["latest_event"]
        family["latest_event_counts"][latest] = family["latest_event_counts"].get(latest, 0) + 1
        for event in trial["events"]:
            event_counts[event["event_type"]] = event_counts.get(event["event_type"], 0) + 1

    families = []
    for family in sorted(by_family.values(), key=lambda row: row["family_id"]):
        family["hypotheses"] = sorted(family["hypotheses"])
        families.append(family)
    return {
        "trial_count": len(trials),
        "run_count": len(runs),
        "linked_run_count": len(linked_run_ids),
        "unregistered_run_count": sum(run["run_id"] not in linked_run_ids for run in runs),
        "family_count": len(families),
        "event_counts": dict(sorted(event_counts.items())),
        "families": families,
        "warning": (
            "This summary counts registered attempts and linked runs. It cannot "
            "recover experiments that were never entered into the ledger."
        ),
    }



def ledger_test_results(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Recompute global and family BH/BY adjustments over stored p-value fields."""
    records = []
    trials = list_trials(path)
    trial_by_run = {
        event["run_id"]: trial
        for trial in trials
        for event in trial["events"]
        if event["run_id"] is not None
    }

    def collect_p_values(value, location=()):
        if isinstance(value, dict):
            for key, item in value.items():
                child_location = (*location, str(key))
                if key in {"shift_test_p", "p_value"} and item is not None:
                    yield child_location, float(item)
                else:
                    yield from collect_p_values(item, child_location)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from collect_p_values(item, (*location, str(index)))

    for run in list_runs(path, limit=limit):
        trial = trial_by_run.get(run["run_id"])
        if trial:
            family_id = trial["family_id"]
        elif run["status"] == "confirmatory" and run["config"].get("manifest_hash"):
            family_id = run["config"].get("family_id", "legacy-unregistered")
        else:
            family_id = "legacy-unregistered"
        for location, p_value in collect_p_values(run["metrics"]):
            records.append({
                "run_id": run["run_id"],
                "config_hash": run["config_hash"],
                "hypothesis_id": run["config"].get("hypothesis_id", "unspecified"),
                "trial_id": trial["trial_id"] if trial else None,
                "family_id": family_id,
                "test_path": "/".join(location),
                "p_value": p_value,
            })
    p_values = [record["p_value"] for record in records]
    adjusted = benjamini_hochberg(p_values)
    dependence_adjusted = benjamini_yekutieli(p_values)
    for record, q_value, by_q_value in zip(records, adjusted, dependence_adjusted):
        record["ledger_bh_q_value_global"] = float(q_value)
        record["ledger_by_q_value_global"] = float(by_q_value)
    family_groups = {}
    for index, record in enumerate(records):
        family_groups.setdefault(record["family_id"], []).append(index)
    for indices in family_groups.values():
        family_p_values = [records[index]["p_value"] for index in indices]
        family_q = benjamini_hochberg(family_p_values)
        family_by_q = benjamini_yekutieli(family_p_values)
        for index, q_value, by_q_value in zip(indices, family_q, family_by_q):
            records[index]["ledger_bh_q_value_family"] = float(q_value)
            records[index]["ledger_by_q_value_family"] = float(by_q_value)
    return records



def register_confirmatory_run(
    path: str | Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    *,
    manifest_path: str | Path,
    trial_id: str,
    git_commit: str | None = None,
    artifacts: dict[str, Any] | None = None,
    notes: str = "",
    created_at: str | None = None,
) -> dict[str, str]:
    """Register a confirmatory result only when its immutable family manifest verifies.

    The manifest binds the run to a predeclared family. The exact configuration
    must also have been preregistered as a trial and explicitly started. The
    caller must include the matching family_id in config.
    """
    manifest = load_manifest(manifest_path)
    family_id = config.get("family_id")
    if family_id != manifest["family_id"]:
        raise ValueError("config family_id does not match registered manifest")
    trials = {trial["trial_id"]: trial for trial in list_trials(path)}
    if trial_id not in trials:
        raise KeyError(f"unknown preregistered trial: {trial_id}")
    trial = trials[trial_id]
    if trial["family_id"] != family_id:
        raise ValueError("trial family_id does not match registered manifest")
    if trial["primary_metric"] != manifest["primary_endpoint"]:
        raise ValueError("trial primary_metric does not match manifest primary_endpoint")
    manifest_time = datetime.fromisoformat(
        manifest["registered_at"].replace("Z", "+00:00")
    )
    trial_time = datetime.fromisoformat(
        trial["preregistered_at"].replace("Z", "+00:00")
    )
    if manifest_time.tzinfo is None or trial_time.tzinfo is None:
        raise ValueError("manifest and trial registration times must include timezones")
    if manifest_time > trial_time:
        raise ValueError("family manifest must be registered before its trials")
    confirmatory_config = dict(config)
    confirmatory_config["evidence_stage"] = "confirmatory"
    confirmatory_config["manifest_hash"] = manifest["manifest_hash"]
    return register_run(
        path, confirmatory_config, metrics, status="confirmatory",
        git_commit=git_commit, artifacts=artifacts, notes=notes,
        created_at=created_at, trial_id=trial_id,
    )

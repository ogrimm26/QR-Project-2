from __future__ import annotations

import json

import pytest

from alphaforge.experiment_ledger import (
    ledger_test_results, list_runs, preregister_trial, record_trial_event,
    register_confirmatory_run,
)
from alphaforge.research_registry import (
    load_manifest,
    manifest_hash,
    register_manifest,
    validate_manifest,
)


def valid_manifest():
    return {
        "family_id": "FLOW-2026-001",
        "registered_at": "2026-12-17T10:00:00+00:00",
        "protocol_version": "1.0",
        "hypotheses": ["Flow imbalance predicts next-period returns."],
        "universe": {"instruments": ["BTCUSDT"], "venues": ["binance"]},
        "sample": {"start": "2024-01-01T00:00:00+00:00",
                   "end": "2025-01-01T00:00:00+00:00"},
        "frequency": "1min",
        "data_tier": "trade_aggregates",
        "target": {"definition": "forward_log_return", "horizon_bars": 5},
        "features": ["ofi", "sign_entropy"],
        "model_variants": ["ridge", "hist_gradient_boosting"],
        "split": {"method": "expanding_walk_forward", "folds": 5,
                  "embargo_bars": 5},
        "primary_endpoint": "paired_oos_spearman_ic_vs_momentum",
        "baselines": ["momentum"],
        "null_tests": ["circular_shift", "block_bootstrap"],
        "cost_scenarios": [{"name": "base", "fee_bps": 5},
                           {"name": "stress", "fee_bps": 12}],
        "promotion_criteria": ["positive_incremental_oos_ic",
                               "stable_across_folds"],
    }


def test_valid_manifest_passes_validation():
    validate_manifest(valid_manifest())


def test_missing_required_field_is_rejected():
    manifest = valid_manifest()
    del manifest["primary_endpoint"]
    with pytest.raises(ValueError, match="primary_endpoint"):
        validate_manifest(manifest)


def test_timezone_naive_registration_time_is_rejected():
    manifest = valid_manifest()
    manifest["registered_at"] = "2026-12-19T10:00:00"
    with pytest.raises(ValueError, match="timezone"):
        validate_manifest(manifest)


def test_invalid_sample_order_is_rejected():
    manifest = valid_manifest()
    manifest["sample"]["start"] = "2025-01-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="precede"):
        validate_manifest(manifest)


def test_exploratory_manifest_cannot_be_registered_as_confirmatory():
    manifest = valid_manifest()
    manifest["status"] = "exploratory"
    with pytest.raises(ValueError, match="confirmatory"):
        validate_manifest(manifest)


def test_manifest_hash_is_deterministic_and_order_independent():
    first = valid_manifest()
    second = dict(reversed(list(first.items())))
    assert manifest_hash(first) == manifest_hash(second)


def test_registration_is_immutable_and_round_trips(tmp_path):
    path = tmp_path / "families" / "FLOW-2026-001.json"
    manifest = valid_manifest()

    result = register_manifest(path, manifest)
    loaded = load_manifest(path)

    assert result["family_id"] == loaded["family_id"]
    assert result["manifest_hash"] == loaded["manifest_hash"]
    with pytest.raises(FileExistsError, match="immutable"):
        register_manifest(path, manifest)


def test_tampered_manifest_fails_hash_verification(tmp_path):
    path = tmp_path / "family.json"
    register_manifest(path, valid_manifest())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["primary_endpoint"] = "changed_after_registration"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="hash verification"):
        load_manifest(path)



def test_confirmatory_ledger_run_requires_matching_registered_manifest(tmp_path):
    from alphaforge.research_registry import register_manifest

    manifest = valid_manifest()
    manifest_path = tmp_path / "family.json"
    register_manifest(manifest_path, manifest)
    ledger_path = tmp_path / "ledger.sqlite"

    registered = load_manifest(manifest_path)
    confirmatory_config = {
        "family_id": manifest["family_id"],
        "hypothesis_id": "HXX",
        "evidence_stage": "confirmatory",
        "manifest_hash": registered["manifest_hash"],
    }
    trial = preregister_trial(
        ledger_path, "HXX", manifest["family_id"], confirmatory_config,
        rationale="Test exact manifest-bound configuration.",
        primary_metric=manifest["primary_endpoint"],
        preregistered_at="2026-12-18T10:01:00+00:00",
    )
    record_trial_event(
        ledger_path, trial["trial_id"], "started",
        occurred_at="2026-12-18T10:02:00+00:00",
    )
    result = register_confirmatory_run(
        ledger_path, {"family_id": manifest["family_id"], "hypothesis_id": "HXX"},
        {"primary_metric": 0.12, "results": [{"p_value": 0.02}]},
        manifest_path=manifest_path,
        trial_id=trial["trial_id"],
    )
    run = list_runs(ledger_path)[0]
    assert result["run_id"] == run["run_id"]
    assert run["status"] == "confirmatory"
    assert run["config"]["manifest_hash"] == load_manifest(manifest_path)["manifest_hash"]
    assert ledger_test_results(ledger_path)[0]["family_id"] == manifest["family_id"]


def test_confirmatory_ledger_rejects_mismatched_family_id(tmp_path):
    from alphaforge.research_registry import register_manifest

    manifest_path = tmp_path / "family.json"
    register_manifest(manifest_path, valid_manifest())
    with pytest.raises(ValueError, match="family_id"):
        register_confirmatory_run(
            tmp_path / "ledger.sqlite", {"family_id": "OTHER-FAMILY"},
            {"primary_metric": 0.12}, manifest_path=manifest_path,
            trial_id="unknown-trial",
        )

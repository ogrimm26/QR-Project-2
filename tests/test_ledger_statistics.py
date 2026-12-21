import sqlite3

import numpy as np
import pytest

from alphaforge.experiment_ledger import (
    configuration_hash,
    ledger_test_results,
    list_runs,
    list_trials,
    preregister_trial,
    record_trial_event,
    register_run,
)
from alphaforge.statistics import (
    block_bootstrap_ci, block_bootstrap_ic_ci, block_bootstrap_ic_sensitivity,
)


def test_configuration_hash_is_order_independent():
    assert configuration_hash({"a": 1, "b": 2}) == configuration_hash({"b": 2, "a": 1})


def test_ledger_reopen_and_same_config_keeps_both_runs(tmp_path):
    path = tmp_path / "research.sqlite"
    config = {"hypothesis": "H02", "horizon": 5, "seed": 19}
    first = register_run(path, config, {"ic": 0.03}, created_at="2026-01-01T00:00:00Z")
    second = register_run(path, dict(reversed(list(config.items()))), {"ic": 0.04},
                          created_at="2026-01-02T00:00:00Z")
    runs = list_runs(path)
    assert first["config_hash"] == second["config_hash"]
    assert len(runs) == 2
    assert runs[0]["metrics"]["ic"] == 0.04


def test_ledger_is_append_only(tmp_path):
    path = tmp_path / "research.sqlite"
    run = register_run(path, {"hypothesis": "H03"}, {"ic": 0.01})
    with sqlite3.connect(path) as connection, pytest.raises(
        sqlite3.IntegrityError, match="append-only"
    ):
        connection.execute("DELETE FROM runs WHERE run_id = ?", (run["run_id"],))


def test_ledger_normalizes_nonfinite_metrics_to_null(tmp_path):
    register_run(tmp_path / "research.sqlite", {"hypothesis": "H01"}, {"ic": float("nan")})
    assert list_runs(tmp_path / "research.sqlite")[0]["metrics"]["ic"] is None


def test_block_bootstrap_is_reproducible_and_reports_ci():
    rng = np.random.default_rng(5)
    values = rng.normal(0.01, 0.03, 500)
    first = block_bootstrap_ci(values, block_length=8, n_bootstrap=200, random_state=7)
    second = block_bootstrap_ci(values, block_length=8, n_bootstrap=200, random_state=7)
    assert first == second
    assert first["lower"] <= first["estimate"] <= first["upper"]


def test_paired_block_bootstrap_ic_ci():
    rng = np.random.default_rng(11)
    target = rng.normal(size=300)
    prediction = target + rng.normal(scale=0.5, size=300)
    result = block_bootstrap_ic_ci(
        prediction, target, block_length=6, n_bootstrap=200, random_state=3
    )
    assert result["estimate"] > 0.7
    assert result["lower"] <= result["estimate"] <= result["upper"]


def test_bootstrap_rejects_invalid_block_length():
    with pytest.raises(ValueError):
        block_bootstrap_ci(np.arange(20), block_length=21)


def test_bootstrap_rejects_multidimensional_values():
    with pytest.raises(ValueError, match="one-dimensional"):
        block_bootstrap_ci(np.ones((20, 2)))


def test_rank_bootstrap_handles_constant_predictions():
    result = block_bootstrap_ic_ci(np.ones(30), np.arange(30), n_bootstrap=100)
    assert np.isnan(result["estimate"])
    assert np.isnan(result["lower"])



def test_ledger_bh_adjustment_spans_registered_runs(tmp_path):
    path = tmp_path / "research.sqlite"
    register_run(path, {"hypothesis_id": "H02", "trial": 1},
                 {"results": [{"family": "flow", "model": "ridge", "shift_test_p": 0.01}]})
    register_run(path, {"hypothesis_id": "H03", "trial": 2},
                 {"results": [{"family": "event", "model": "ridge", "shift_test_p": 0.04}]})
    register_run(path, {"hypothesis_id": "H04", "trial": 3},
                 {"results": [{"family": "impact", "model": "ridge", "shift_test_p": 0.03}]})
    results = ledger_test_results(path)
    assert len(results) == 3
    assert len(list_runs(path, limit=None)) == 3
    q_values = sorted(item["ledger_bh_q_value_global"] for item in results)
    assert np.allclose(q_values, [0.03, 0.04, 0.04])
    by_values = sorted(item["ledger_by_q_value_global"] for item in results)
    assert np.allclose(by_values, [0.055, 0.07333333333333333, 0.07333333333333333])


def test_ledger_serializes_numpy_scalar_metrics(tmp_path):
    path = tmp_path / "research.sqlite"
    register_run(path, {"hypothesis_id": "H02"}, {"ic": np.float64(0.125)})
    assert list_runs(path)[0]["metrics"]["ic"] == 0.125


def test_ledger_serializes_datetime_provenance(tmp_path):
    import pandas as pd

    path = tmp_path / "research.sqlite"
    register_run(path, {"hypothesis_id": "H12"}, {"cutoff": pd.Timestamp("2026-01-01", tz="UTC")})
    assert list_runs(path)[0]["metrics"]["cutoff"] == "2026-01-01T00:00:00+00:00"



def test_preregistered_trial_is_frozen_and_run_must_match(tmp_path):
    path = tmp_path / "research.sqlite"
    config = {"horizon": 5, "model": "ridge", "seed": 19}
    trial = preregister_trial(
        path, "H02", "H02-BTC-1M-2026", config,
        rationale="Test incremental entropy information beyond OFI.",
        primary_metric="paired_oos_spearman_ic",
        direction="greater",
        preregistered_at="2026-12-19T10:00:00+00:00",
    )
    assert trial["config_hash"] == configuration_hash(
        {"hypothesis_id": "H02", "evidence_stage": "exploratory", **config}
    )
    record_trial_event(
        path, trial["trial_id"], "started",
        occurred_at="2026-12-19T10:01:00+00:00",
    )
    run = register_run(
        path, {"hypothesis_id": "H02", **config}, {"results": []},
        trial_id=trial["trial_id"],
        created_at="2026-12-19T10:02:00+00:00",
    )
    assert list_runs(path)[0]["run_id"] == run["run_id"]
    registered = list_trials(path)[0]
    assert registered["latest_event"] == "run_registered"
    assert [event["event_type"] for event in registered["events"]] == [
        "preregistered", "started", "run_registered"
    ]


def test_preregistered_trial_rejects_changed_configuration(tmp_path):
    path = tmp_path / "research.sqlite"
    trial = preregister_trial(
        path, "H03", "H03-FAMILY", {"horizon": 1},
        rationale="Predeclared event clustering test.",
        primary_metric="spearman_ic",
    )
    with pytest.raises(ValueError, match="does not match"):
        register_run(
            path, {"hypothesis_id": "H03", "horizon": 5}, {"results": []},
            trial_id=trial["trial_id"],
        )
    assert list_runs(path) == []


def test_failed_and_abandoned_trials_remain_visible(tmp_path):
    path = tmp_path / "research.sqlite"
    failed = preregister_trial(
        path, "H04", "H04-FAMILY", {"window": 20},
        rationale="Predeclared impact convexity window.",
        primary_metric="incremental_ic",
    )
    abandoned = preregister_trial(
        path, "H04", "H04-FAMILY", {"window": 40},
        rationale="Alternative predeclared window.",
        primary_metric="incremental_ic",
    )
    record_trial_event(path, failed["trial_id"], "started")
    record_trial_event(path, failed["trial_id"], "failed",
                       details={"reason": "insufficient observations"})
    record_trial_event(path, abandoned["trial_id"], "abandoned",
                       details={"reason": "data quality"})
    trials = list_trials(path)
    assert len(trials) == 2
    assert {trial["latest_event"] for trial in trials} == {"failed", "abandoned"}


def test_trial_registry_and_events_are_append_only(tmp_path):
    path = tmp_path / "research.sqlite"
    trial = preregister_trial(
        path, "H05", "H05-FAMILY", {"venue": "A"},
        rationale="Venue fragmentation test.",
        primary_metric="incremental_ic",
    )
    import sqlite3

    with sqlite3.connect(path) as connection, pytest.raises(
        sqlite3.IntegrityError, match="immutable"
    ):
        connection.execute(
            "UPDATE trial_registry SET rationale = 'changed' WHERE trial_id = ?",
            (trial["trial_id"],),
        )
    record_trial_event(path, trial["trial_id"], "excluded")
    with sqlite3.connect(path) as connection, pytest.raises(
        sqlite3.IntegrityError, match="append-only"
    ):
        connection.execute(
            "DELETE FROM trial_events WHERE trial_id = ?", (trial["trial_id"],)
        )


def test_trial_registry_validates_family_and_direction(tmp_path):
    path = tmp_path / "research.sqlite"
    with pytest.raises(ValueError, match="family_id"):
        preregister_trial(
            path, "H02", " ", {"horizon": 1},
            rationale="Test", primary_metric="IC",
        )
    with pytest.raises(ValueError, match="direction"):
        preregister_trial(
            path, "H02", "FAMILY", {"horizon": 1},
            rationale="Test", primary_metric="IC", direction="up",
        )



def test_ledger_bh_uses_exact_preregistered_trial_family(tmp_path):
    path = tmp_path / "research.sqlite"
    trial_a = preregister_trial(
        path, "H02", "FLOW-FAMILY", {"variant": "a"},
        rationale="Primary OFI baseline comparison.",
        primary_metric="incremental_ic",
    )
    trial_b = preregister_trial(
        path, "H02", "FLOW-FAMILY", {"variant": "b"},
        rationale="Alternative predeclared entropy window.",
        primary_metric="incremental_ic",
    )
    trial_c = preregister_trial(
        path, "H03", "EVENT-FAMILY", {"variant": "c"},
        rationale="Independent event clustering test.",
        primary_metric="incremental_ic",
    )
    for trial in (trial_a, trial_b, trial_c):
        record_trial_event(path, trial["trial_id"], "started")
    register_run(
        path, {"hypothesis_id": "H02", "variant": "a"},
        {"results": [{"family": "flow", "model": "ridge", "shift_test_p": 0.01}]},
        trial_id=trial_a["trial_id"],
    )
    register_run(
        path, {"hypothesis_id": "H02", "variant": "b"},
        {"results": [{"family": "flow", "model": "ridge", "shift_test_p": 0.04}]},
        trial_id=trial_b["trial_id"],
    )
    register_run(
        path, {"hypothesis_id": "H03", "variant": "c"},
        {"results": [{"family": "event", "model": "ridge", "shift_test_p": 0.03}]},
        trial_id=trial_c["trial_id"],
    )
    results = ledger_test_results(path)
    assert {item["family_id"] for item in results} == {
        "FLOW-FAMILY", "EVENT-FAMILY"
    }
    flow = sorted(
        (item for item in results if item["family_id"] == "FLOW-FAMILY"),
        key=lambda item: item["p_value"],
    )
    assert np.allclose(
        [item["ledger_bh_q_value_family"] for item in flow], [0.02, 0.04]
    )
    assert np.allclose(
        [item["ledger_by_q_value_family"] for item in flow], [0.03, 0.06]
    )
    assert all(item["trial_id"] for item in results)
    assert all("ledger_bh_q_value_global" in item for item in results)
    assert all("ledger_by_q_value_global" in item for item in results)


def test_legacy_runs_are_explicitly_unregistered_in_multiplicity_view(tmp_path):
    path = tmp_path / "research.sqlite"
    register_run(
        path, {"hypothesis_id": "H02"},
        {"results": [{"shift_test_p": 0.02}]},
    )
    result = ledger_test_results(path)[0]
    assert result["family_id"] == "legacy-unregistered"
    assert result["trial_id"] is None



def test_preregistered_run_requires_started_event(tmp_path):
    path = tmp_path / "research.sqlite"
    config = {"hypothesis_id": "H06", "window": 20}
    trial = preregister_trial(
        path, "H06", "H06-FAMILY", config,
        rationale="Predeclared volatility forecast window.",
        primary_metric="paired_oos_mae",
        preregistered_at="2026-12-19T10:00:00+00:00",
    )
    with pytest.raises(ValueError, match="started event"):
        register_run(
            path, config, {"results": []}, trial_id=trial["trial_id"],
            created_at="2026-12-19T10:01:00+00:00",
        )



def test_trial_preregistration_requires_timezone_aware_timestamp(tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        preregister_trial(
            tmp_path / "research.sqlite", "H02", "FLOW-FAMILY",
            {"horizon": 1}, rationale="Predeclared test.",
            primary_metric="incremental_ic",
            preregistered_at="2026-12-19T10:00:00",
        )



def test_trial_events_must_follow_preregistration_chronologically(tmp_path):
    path = tmp_path / "research.sqlite"
    trial = preregister_trial(
        path, "H09", "H09-FAMILY", {"horizon": 2},
        rationale="Predeclared shock recovery horizon.",
        primary_metric="incremental_ic",
        preregistered_at="2026-12-19T10:00:00+00:00",
    )
    with pytest.raises(ValueError, match="after preregistration"):
        record_trial_event(
            path, trial["trial_id"], "started",
            occurred_at="2026-12-19T10:00:00+00:00",
        )
    record_trial_event(
        path, trial["trial_id"], "started",
        occurred_at="2026-12-19T10:01:00+00:00",
    )
    with pytest.raises(ValueError, match="chronological"):
        record_trial_event(
            path, trial["trial_id"], "failed",
            occurred_at="2026-12-19T10:00:30+00:00",
        )



def test_ledger_fdr_collects_nested_regime_and_loss_tests(tmp_path):
    path = tmp_path / "research.sqlite"
    register_run(
        path, {"hypothesis_id": "H20"},
        {
            "results": [{"family": "macro", "shift_test_p": 0.01}],
            "regime_results": [{"family": "macro", "shift_test_p": 0.02}],
            "conditional_loss_tests": [
                {"regime_axis": "credit", "p_value": 0.03}
            ],
        },
    )
    results = ledger_test_results(path)
    assert len(results) == 3
    assert {item["test_path"].split("/")[0] for item in results} == {
        "results", "regime_results", "conditional_loss_tests"
    }
    assert all(np.isfinite(item["ledger_bh_q_value_global"]) for item in results)



def test_degenerate_ic_bootstrap_reports_finite_pair_count():
    prediction = np.ones(30)
    target = np.arange(30, dtype=float)
    prediction[[2, 7, 19]] = np.nan

    result = block_bootstrap_ic_ci(
        prediction, target, block_length=5, n_bootstrap=100
    )

    assert np.isnan(result["estimate"])
    assert result["observations"] == 27
    assert result["time_axis_observations"] == 30



def test_ic_sensitivity_preserves_missing_timestamp_axis_across_blocks():
    rng = np.random.default_rng(41)
    target = rng.normal(size=120)
    prediction = target + rng.normal(scale=0.6, size=120)
    target[[11, 12, 57, 58, 59]] = np.nan

    results = block_bootstrap_ic_sensitivity(
        prediction, target, block_lengths=[5, 10, 20],
        horizon=5, n_bootstrap=100, random_state=9,
    )

    assert [row["block_length"] for row in results] == [5, 10, 20]
    assert all(row["observations"] == 115 for row in results)
    assert all(row["time_axis_observations"] == 120 for row in results)


def test_ic_sensitivity_rejects_blocks_shorter_than_horizon():
    with pytest.raises(ValueError, match="integer >= horizon"):
        block_bootstrap_ic_sensitivity(
            np.arange(30), np.arange(30),
            block_lengths=[4, 8], horizon=5, n_bootstrap=100,
        )



def test_trial_search_summary_counts_failed_abandoned_and_unregistered_runs(tmp_path):
    from alphaforge.experiment_ledger import (
        preregister_trial,
        record_trial_event,
        register_run,
        trial_search_summary,
    )

    path = tmp_path / "search.sqlite"
    trial_a = preregister_trial(
        path, "H25", "H25-SHELLS", {"shell": "1-1"},
        rationale="Test best-level shell.", primary_metric="spearman_ic",
        preregistered_at="2026-12-20T10:00:00+00:00",
    )
    record_trial_event(path, trial_a["trial_id"], "started",
                       occurred_at="2026-12-20T10:01:00+00:00")
    register_run(path, {"hypothesis_id": "H25", "shell": "1-1"},
                 {"spearman_ic": 0.01},
                 created_at="2026-12-20T10:02:00+00:00",
                 trial_id=trial_a["trial_id"])

    trial_b = preregister_trial(
        path, "H25", "H25-SHELLS", {"shell": "51-100"},
        rationale="Test deep shell.", primary_metric="spearman_ic",
        preregistered_at="2026-12-20T10:03:00+00:00",
    )
    record_trial_event(path, trial_b["trial_id"], "started",
                       occurred_at="2026-12-20T10:04:00+00:00")
    record_trial_event(path, trial_b["trial_id"], "failed",
                       details={"reason": "insufficient depth coverage"},
                       occurred_at="2026-12-20T10:05:00+00:00")

    trial_c = preregister_trial(
        path, "H25", "H25-SHELLS", {"shell": "11-50"},
        rationale="Test middle-depth shell.", primary_metric="spearman_ic",
        preregistered_at="2026-12-20T10:06:00+00:00",
    )
    record_trial_event(path, trial_c["trial_id"], "abandoned",
                       details={"reason": "data window unavailable"},
                       occurred_at="2026-12-20T10:07:00+00:00")

    register_run(path, {"hypothesis_id": "H25", "shell": "unregistered"},
                 {"p_value": 0.8},
                 created_at="2026-12-20T10:08:00+00:00")
    summary = trial_search_summary(path)
    assert summary["trial_count"] == 3
    assert summary["run_count"] == 2
    assert summary["linked_run_count"] == 1
    assert summary["unregistered_run_count"] == 1
    assert summary["family_count"] == 1
    family = summary["families"][0]
    assert family["trial_count"] == 3
    assert family["latest_event_counts"] == {
        "run_registered": 1, "failed": 1, "abandoned": 1,
    }
    assert summary["event_counts"]["preregistered"] == 3
    assert summary["event_counts"]["started"] == 2
    assert "never entered" in summary["warning"]

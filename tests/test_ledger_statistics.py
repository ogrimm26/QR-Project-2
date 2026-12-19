import sqlite3

import numpy as np
import pytest

from alphaforge.experiment_ledger import (
    configuration_hash,
    ledger_test_results,
    list_runs,
    register_run,
)
from alphaforge.statistics import block_bootstrap_ci, block_bootstrap_ic_ci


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
    q_values = sorted(item["ledger_bh_q_value"] for item in results)
    assert np.allclose(q_values, [0.03, 0.04, 0.04])


def test_ledger_serializes_numpy_scalar_metrics(tmp_path):
    path = tmp_path / "research.sqlite"
    register_run(path, {"hypothesis_id": "H02"}, {"ic": np.float64(0.125)})
    assert list_runs(path)[0]["metrics"]["ic"] == 0.125


def test_ledger_serializes_datetime_provenance(tmp_path):
    import pandas as pd

    path = tmp_path / "research.sqlite"
    register_run(path, {"hypothesis_id": "H12"}, {"cutoff": pd.Timestamp("2026-01-01", tz="UTC")})
    assert list_runs(path)[0]["metrics"]["cutoff"] == "2026-01-01T00:00:00+00:00"

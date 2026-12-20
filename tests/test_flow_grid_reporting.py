import json

import pandas as pd
import pytest

from alphaforge.flow_grid_reporting import (
    EXPECTED_FAMILIES,
    EXPECTED_SCENARIOS,
    aggregate_flow_grid,
)


def _write_cell(root, cell, p_value=0.01, *, horizon=1, digest=None):
    folder = root / cell
    folder.mkdir(parents=True)
    report = {
        "status": "completed",
        "horizon_bars": horizon,
        "execution_delay_bars": 1,
        "data_provenance": {
            "sha256": digest or "a" * 64,
            "trade_rows": 1000,
            "forecast_horizon_bars": horizon,
            "execution_delay_bars": 1,
            "bar_seconds": 60,
            "timestamp_min_utc": "2026-08-01T00:00:00+00:00",
            "timestamp_max_utc": "2026-08-07T23:59:00+00:00",
        },
        "results": [
            {
                "family": family,
                "spearman_ic": 0.01,
                "ic_ci_lower": -0.01,
                "ic_ci_upper": 0.03,
                "shift_test_p": p_value,
                "bh_q_value": p_value,
                "observations": 100,
                "fold_count": 5,
                "positive_fold_fraction": 0.6,
            }
            for family in sorted(EXPECTED_FAMILIES)
        ],
    }
    (folder / "research_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    pd.DataFrame([
        {
            "family": family,
            "scenario": scenario,
            "net_return": -0.1,
            "screen_pass": False,
        }
        for family in sorted(EXPECTED_FAMILIES)
        for scenario in sorted(EXPECTED_SCENARIOS)
    ]).to_csv(folder / "economic_screen.csv", index=False)


def test_flow_grid_applies_one_bh_correction_across_cells(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1", 0.01)
    _write_cell(tmp_path, "eth_aug_h1", 0.04, digest="b" * 64)
    output = tmp_path / "aggregate"

    summary = aggregate_flow_grid(
        tmp_path,
        output,
        study_id="ALPHA-002",
        expected_report_count=2,
        expected_horizon_counts={1: 2},
    )
    predictive = pd.read_csv(output / "predictive_results.csv")

    assert summary["predictive_comparison_count"] == 10
    assert summary["finite_p_value_count"] == 10
    assert summary["global_bh_significant_count"] == 10
    assert summary["global_by_significant_count"] == 0
    assert (predictive["global_by_q_value"] >= predictive["global_bh_q_value"]).all()
    assert predictive["global_bh_q_value"].tolist() == [0.02] * 5 + [0.04] * 5
    assert len(pd.read_csv(output / "cell_manifest.csv")) == 2
    assert len(pd.read_csv(output / "economic_results.csv")) == 30


def test_flow_grid_rejects_incomplete_report_count(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    with pytest.raises(ValueError, match="expected 2 reports"):
        aggregate_flow_grid(
            tmp_path,
            tmp_path / "out",
            study_id="ALPHA-002",
            expected_report_count=2,
            expected_horizon_counts={1: 2},
        )


def test_flow_grid_rejects_nonfinite_p_values(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    report_path = tmp_path / "btc_aug_h1" / "research_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["results"][0]["shift_test_p"] = float("nan")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="finite p-value"):
        aggregate_flow_grid(
            tmp_path,
            tmp_path / "out",
            study_id="ALPHA-002",
            expected_report_count=1,
            expected_horizon_counts={1: 1},
        )


def test_flow_grid_rejects_wrong_horizon_grid(tmp_path):
    _write_cell(tmp_path, "btc_aug_h5", horizon=5)
    with pytest.raises(ValueError, match="horizon counts"):
        aggregate_flow_grid(
            tmp_path,
            tmp_path / "out",
            study_id="ALPHA-003",
            expected_report_count=1,
            expected_horizon_counts={10: 1},
        )


def test_flow_grid_rejects_incomplete_economic_grid(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    path = tmp_path / "btc_aug_h1" / "economic_screen.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="economic rows"):
        aggregate_flow_grid(
            tmp_path,
            tmp_path / "out",
            study_id="ALPHA-002",
            expected_report_count=1,
            expected_horizon_counts={1: 1},
        )

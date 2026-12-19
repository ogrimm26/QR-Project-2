import json

import pandas as pd
import pytest

from alphaforge.h02_reporting import aggregate_h02_artifacts


def _write_cell(root, cell, p_value, net_return):
    folder = root / cell
    folder.mkdir(parents=True)
    report = {
        "status": "completed",
        "horizon_bars": 1,
        "execution_delay_bars": 1,
        "data_provenance": {"sha256": f"sha-{cell}"},
        "results": [{
            "family": "interaction",
            "model": "ridge",
            "spearman_ic": 0.02,
            "ic_ci_lower": -0.01,
            "ic_ci_upper": 0.04,
            "shift_test_p": p_value,
            "bh_q_value": p_value,
            "observations": 100,
        }],
    }
    (folder / "research_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    pd.DataFrame([{
        "family": "interaction",
        "model": "ridge",
        "comparison_baseline": "momentum",
        "scenario": "base",
        "net_return": net_return,
        "total_turnover": 12.0,
        "screen_pass": False,
    }]).to_csv(folder / "economic_screen.csv", index=False)


def test_h02_aggregation_applies_global_bh_across_reports(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1", 0.01, -0.2)
    _write_cell(tmp_path, "eth_aug_h1", 0.04, -0.3)
    output = tmp_path / "aggregate"

    summary = aggregate_h02_artifacts(
        tmp_path, output, expected_report_count=2
    )
    predictive = pd.read_csv(output / "predictive_results.csv")

    assert summary["report_count"] == 2
    assert summary["predictive_comparison_count"] == 2
    assert predictive["global_bh_q_value"].tolist() == [0.02, 0.04]
    assert summary["global_bh_significant_count"] == 2
    assert len(summary["data_fingerprints"]) == 2


def test_h02_aggregation_rejects_missing_report_count(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1", 0.01, -0.2)
    with pytest.raises(ValueError, match="expected 12 reports"):
        aggregate_h02_artifacts(tmp_path, tmp_path / "out")

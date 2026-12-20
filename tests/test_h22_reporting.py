import json

import pandas as pd
import pytest

from alphaforge.h22_reporting import (
    EXPECTED_FAMILIES,
    aggregate_h22_artifacts,
)


def _write_cell(root, cell, p_values, *, horizon=5, digest=None):
    folder = root / cell
    folder.mkdir(parents=True)
    report = {
        "status": "completed",
        "horizon_bars": horizon,
        "execution_delay_bars": 1,
        "data_provenance": {
            "sha256": digest or (cell.encode().hex() * 4)[:64].ljust(64, "0"),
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
                "shift_test_p": p_values[index],
                "bh_q_value": p_values[index],
                "observations": 100,
                "fold_count": 5,
                "positive_fold_fraction": 0.6,
            }
            for index, family in enumerate(sorted(EXPECTED_FAMILIES))
        ],
        "paired_comparisons_vs_baseline": [
            {"family": "H22_full", "delta_spearman_ic": 0.01}
        ],
        "paired_comparisons_vs_linear_flow": [
            {"family": "H22_full", "delta_spearman_ic": 0.005}
        ],
    }
    (folder / "mechanism_report.json").write_text(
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
        for scenario in ("optimistic", "base", "stressed")
    ]).to_csv(folder / "economic_screen.csv", index=False)


def test_h22_aggregation_corrects_across_all_cells_and_families(tmp_path):
    _write_cell(tmp_path, "btc_aug_h5", [0.001, 0.01, 0.02, 0.03, 0.04, 0.05])
    _write_cell(tmp_path, "eth_aug_h5", [0.002, 0.012, 0.022, 0.032, 0.042, 0.052])
    output = tmp_path / "aggregate"

    summary = aggregate_h22_artifacts(
        tmp_path, output, expected_report_count=2
    )
    predictive = pd.read_csv(output / "predictive_results.csv")

    assert summary["report_count"] == 2
    assert summary["predictive_comparison_count"] == 12
    assert summary["finite_p_value_count"] == 12
    assert summary["global_by_significant_count"] == int(
        (predictive["global_by_q_value"] < 0.05).sum()
    )
    assert (predictive["global_by_q_value"] >= predictive["global_bh_q_value"]).all()
    assert summary["global_bh_significant_count"] == int(
        (predictive["global_bh_q_value"] < 0.05).sum()
    )
    assert (predictive["global_bh_q_value"] >= predictive["cell_bh_q_value"]).all()
    assert len(pd.read_csv(output / "cell_manifest.csv")) == 2
    assert len(pd.read_csv(output / "paired_comparisons.csv")) == 4
    assert len(pd.read_csv(output / "economic_results.csv")) == 36


def test_h22_aggregation_rejects_incomplete_grid(tmp_path):
    _write_cell(tmp_path, "btc_aug_h5", [0.01] * 6)
    with pytest.raises(ValueError, match="expected 2 reports"):
        aggregate_h22_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=2
        )


def test_h22_aggregation_rejects_nonfinite_p_values(tmp_path):
    _write_cell(tmp_path, "btc_aug_h5", [0.01, 0.02, 0.03, 0.04, 0.05, float("nan")])
    with pytest.raises(ValueError, match="finite shift-test p-value"):
        aggregate_h22_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )


def test_h22_aggregation_rejects_missing_economic_artifact(tmp_path):
    _write_cell(tmp_path, "btc_aug_h5", [0.01] * 6)
    (tmp_path / "btc_aug_h5" / "economic_screen.csv").unlink()
    with pytest.raises(FileNotFoundError, match="economic_screen.csv"):
        aggregate_h22_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )

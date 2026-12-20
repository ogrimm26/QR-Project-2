import json
import pandas as pd
import pytest

from alphaforge.h02_reporting import (
    EXPECTED_BASELINES,
    EXPECTED_FAMILIES,
    EXPECTED_MODELS,
    EXPECTED_SCENARIOS,
    aggregate_h02_artifacts,
)


def _write_cell(root, cell, p_value=0.01, *, horizon=1, digest=None):
    folder = root / cell
    folder.mkdir(parents=True)
    report = {
        "status": "completed",
        "horizon_bars": horizon,
        "execution_delay_bars": 1,
        "data_provenance": {
            "sha256": digest or ("a" * 64),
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
                "model": model,
                "spearman_ic": 0.02,
                "ic_ci_lower": -0.01,
                "ic_ci_upper": 0.04,
                "shift_test_p": p_value,
                "bh_q_value": p_value,
                "observations": 100,
            }
            for family in sorted(EXPECTED_FAMILIES)
            for model in sorted(EXPECTED_MODELS)
        ],
    }
    (folder / "research_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    pd.DataFrame([
        {
            "family": family,
            "model": model,
            "comparison_baseline": baseline,
            "scenario": scenario,
            "net_return": -0.2,
            "total_turnover": 12.0,
            "screen_pass": False,
        }
        for family in sorted(EXPECTED_FAMILIES)
        for model in sorted(EXPECTED_MODELS)
        for baseline in sorted(EXPECTED_BASELINES)
        for scenario in sorted(EXPECTED_SCENARIOS)
    ]).to_csv(folder / "economic_screen.csv", index=False)


def test_h02_aggregation_applies_global_bh_across_reports_and_all_models(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1", 0.01)
    _write_cell(tmp_path, "eth_aug_h1", 0.04, digest="b" * 64)
    output = tmp_path / "aggregate"

    summary = aggregate_h02_artifacts(
        tmp_path, output, expected_report_count=2
    )
    predictive = pd.read_csv(output / "predictive_results.csv")

    assert summary["report_count"] == 2
    assert summary["predictive_comparison_count"] == 16
    assert summary["finite_p_value_count"] == 16
    assert predictive["global_bh_q_value"].tolist() == [0.02] * 8 + [0.04] * 8
    assert summary["global_bh_significant_count"] == 16
    assert summary["global_by_significant_count"] == 0
    assert (predictive["global_by_q_value"] >= predictive["global_bh_q_value"]).all()
    assert len(summary["data_fingerprints"]) == 2
    assert len(pd.read_csv(output / "cell_manifest.csv")) == 2
    assert len(pd.read_csv(output / "economic_results.csv")) == 96


def test_h02_aggregation_rejects_missing_report_count(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    with pytest.raises(ValueError, match="expected 12 reports"):
        aggregate_h02_artifacts(tmp_path, tmp_path / "out")


def test_h02_aggregation_rejects_nonfinite_p_values(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    report_path = tmp_path / "btc_aug_h1" / "research_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["results"][0]["shift_test_p"] = float("nan")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="finite shift-test p-value"):
        aggregate_h02_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )


def test_h02_aggregation_rejects_incomplete_family_model_grid(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    report_path = tmp_path / "btc_aug_h1" / "research_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["results"].pop()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="unique family/model comparisons"):
        aggregate_h02_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )


def test_h02_aggregation_rejects_missing_economic_rows(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    economic_path = tmp_path / "btc_aug_h1" / "economic_screen.csv"
    economic = pd.read_csv(economic_path).iloc[:-1]
    economic.to_csv(economic_path, index=False)
    with pytest.raises(ValueError, match="economic rows"):
        aggregate_h02_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )


def test_h02_aggregation_rejects_bad_data_fingerprint(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1", digest="not-a-sha")
    with pytest.raises(ValueError, match="valid SHA-256"):
        aggregate_h02_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )


def test_h02_aggregation_rejects_missing_economic_artifact(tmp_path):
    _write_cell(tmp_path, "btc_aug_h1")
    (tmp_path / "btc_aug_h1" / "economic_screen.csv").unlink()
    with pytest.raises(FileNotFoundError, match="economic_screen.csv"):
        aggregate_h02_artifacts(
            tmp_path, tmp_path / "out", expected_report_count=1
        )

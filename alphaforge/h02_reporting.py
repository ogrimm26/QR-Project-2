"""Aggregate H02 reports and correct multiplicity across the full suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.falsification import benjamini_hochberg


def aggregate_h02_artifacts(
    artifacts_dir: str | Path,
    output_dir: str | Path,
    *,
    expected_report_count: int | None = 12,
) -> dict:
    """Combine per-cell H02 reports and apply one BH correction to all tests."""
    root = Path(artifacts_dir)
    destination = Path(output_dir)
    report_paths = sorted(root.rglob("research_report.json"))
    if not report_paths:
        raise FileNotFoundError(f"no research_report.json files found under {root}")
    if expected_report_count is not None and len(report_paths) != expected_report_count:
        raise ValueError(
            f"expected {expected_report_count} reports, found {len(report_paths)}"
        )

    predictive_rows: list[dict] = []
    economic_frames: list[pd.DataFrame] = []
    fingerprints: dict[str, str] = {}

    for report_path in report_paths:
        cell = report_path.parent.name
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if report.get("status") != "completed":
            raise ValueError(f"{cell}: research report did not complete")
        provenance = report.get("data_provenance", {})
        fingerprints[cell] = str(provenance.get("sha256", ""))
        for result in report.get("results", []):
            predictive_rows.append({
                "cell": cell,
                "horizon_bars": report.get("horizon_bars"),
                "execution_delay_bars": report.get("execution_delay_bars"),
                "family": result.get("family"),
                "model": result.get("model"),
                "spearman_ic": result.get("spearman_ic", np.nan),
                "ic_ci_lower": result.get("ic_ci_lower", np.nan),
                "ic_ci_upper": result.get("ic_ci_upper", np.nan),
                "shift_test_p": result.get("shift_test_p", np.nan),
                "per_run_bh_q_value": result.get("bh_q_value", np.nan),
                "observations": result.get("observations", 0),
            })

        economic_path = report_path.parent / "economic_screen.csv"
        if not economic_path.exists():
            raise FileNotFoundError(f"{cell}: missing economic_screen.csv")
        economic = pd.read_csv(economic_path)
        economic["cell"] = cell
        economic["horizon_bars"] = report.get("horizon_bars")
        economic_frames.append(economic)

    predictive = pd.DataFrame(predictive_rows)
    if predictive.empty:
        raise ValueError("H02 reports contain no predictive result rows")
    global_q = benjamini_hochberg(predictive["shift_test_p"].to_numpy(dtype=float))
    predictive["global_bh_q_value"] = global_q

    economic = pd.concat(economic_frames, ignore_index=True)
    predictive_summary = (
        predictive.groupby(["family", "model"], as_index=False)
        .agg(
            mean_spearman_ic=("spearman_ic", "mean"),
            positive_ic_cells=("spearman_ic", lambda values: int((values > 0).sum())),
            globally_significant_cells=(
                "global_bh_q_value", lambda values: int((values < 0.05).sum())
            ),
            mean_global_q=("global_bh_q_value", "mean"),
        )
    )
    economic_summary = (
        economic.groupby(
            ["family", "model", "comparison_baseline", "scenario"],
            as_index=False,
        )
        .agg(
            mean_net_return=("net_return", "mean"),
            positive_net_cells=("net_return", lambda values: int((values > 0).sum())),
            mean_turnover=("total_turnover", "mean"),
            screen_pass_cells=("screen_pass", "sum"),
        )
    )

    destination.mkdir(parents=True, exist_ok=True)
    predictive.to_csv(destination / "predictive_results.csv", index=False)
    economic.to_csv(destination / "economic_results.csv", index=False)
    predictive_summary.to_csv(destination / "predictive_summary.csv", index=False)
    economic_summary.to_csv(destination / "economic_summary.csv", index=False)

    summary = {
        "status": "completed",
        "report_count": len(report_paths),
        "predictive_comparison_count": int(len(predictive)),
        "global_bh_significant_count": int((predictive["global_bh_q_value"] < 0.05).sum()),
        "economic_result_rows": int(len(economic)),
        "economic_screen_pass_count": int(economic.loc[
            economic["screen_pass"].astype(bool),
            ["cell", "family", "model", "comparison_baseline"],
        ].drop_duplicates().shape[0]),
        "data_fingerprints": fingerprints,
        "interpretation_boundary": (
            "Global BH is an exploratory correction over the recorded ALPHA-005 "
            "runs only. It does not account for unregistered variants or other "
            "researcher degrees of freedom."
        ),
    }
    with (destination / "aggregate_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    return summary

"""Aggregate ALPHA-004 H22 artifacts with family-wide multiplicity control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli


EXPECTED_FAMILIES = {
    "baseline",
    "linear_flow",
    "H22_symmetric_buy_sell",
    "H22_volatility_interactions",
    "H22_tail_interactions",
    "H22_full",
}


def aggregate_h22_artifacts(
    artifacts_dir: str | Path,
    output_dir: str | Path,
    *,
    expected_report_count: int | None = 8,
) -> dict:
    """Aggregate all ALPHA-004 cells and correct once across the full grid.

    The family is every (asset, period, horizon, model-family) result present
    in the supplied complete artifact set. Cell-local q-values are retained
    only as diagnostics; global_bh_q_value is the inferential correction.
    """
    root = Path(artifacts_dir)
    destination = Path(output_dir)
    report_paths = sorted(root.rglob("mechanism_report.json"))
    if not report_paths:
        raise FileNotFoundError(f"no mechanism_report.json files found under {root}")
    if expected_report_count is not None and len(report_paths) != expected_report_count:
        raise ValueError(
            f"expected {expected_report_count} reports, found {len(report_paths)}"
        )

    predictive_rows: list[dict] = []
    paired_rows: list[dict] = []
    economic_frames: list[pd.DataFrame] = []
    cell_rows: list[dict] = []
    seen_cells: set[str] = set()

    for report_path in report_paths:
        cell = report_path.parent.name
        if cell in seen_cells:
            raise ValueError(f"duplicate H22 cell identifier: {cell}")
        seen_cells.add(cell)
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if report.get("status") != "completed":
            raise ValueError(f"{cell}: mechanism report did not complete")

        provenance = report.get("data_provenance", {})
        digest = provenance.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"{cell}: missing valid SHA-256 data fingerprint")
        horizon = report.get("horizon_bars")
        delay = report.get("execution_delay_bars")
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"{cell}: invalid horizon_bars")
        if not isinstance(delay, int) or delay < 0:
            raise ValueError(f"{cell}: invalid execution_delay_bars")
        if provenance.get("forecast_horizon_bars") != horizon:
            raise ValueError(f"{cell}: report/provenance horizon mismatch")
        if provenance.get("execution_delay_bars") != delay:
            raise ValueError(f"{cell}: report/provenance delay mismatch")

        results = report.get("results", [])
        families = {row.get("family") for row in results}
        if families != EXPECTED_FAMILIES:
            raise ValueError(
                f"{cell}: expected families {sorted(EXPECTED_FAMILIES)}, "
                f"found {sorted(str(value) for value in families)}"
            )
        if len(results) != len(EXPECTED_FAMILIES):
            raise ValueError(f"{cell}: duplicate predictive family rows")

        cell_rows.append({
            "cell": cell,
            "horizon_bars": horizon,
            "execution_delay_bars": delay,
            "data_sha256": digest,
            "trade_rows": provenance.get("trade_rows"),
            "timestamp_min_utc": provenance.get("timestamp_min_utc"),
            "timestamp_max_utc": provenance.get("timestamp_max_utc"),
            "bar_seconds": provenance.get("bar_seconds"),
        })
        for row in results:
            predictive_rows.append({
                "cell": cell,
                "horizon_bars": horizon,
                "execution_delay_bars": delay,
                "family": row.get("family"),
                "spearman_ic": row.get("spearman_ic", np.nan),
                "ic_ci_lower": row.get("ic_ci_lower", np.nan),
                "ic_ci_upper": row.get("ic_ci_upper", np.nan),
                "shift_test_p": row.get("shift_test_p", np.nan),
                "cell_bh_q_value": row.get("bh_q_value", np.nan),
                "observations": row.get("observations", 0),
                "fold_count": row.get("fold_count", 0),
                "positive_fold_fraction": row.get("positive_fold_fraction", np.nan),
            })

        for comparison_name in (
            "paired_comparisons_vs_baseline",
            "paired_comparisons_vs_linear_flow",
        ):
            for row in report.get(comparison_name, []):
                paired_rows.append({
                    "cell": cell,
                    "horizon_bars": horizon,
                    "comparison": comparison_name,
                    **row,
                })

        economic_path = report_path.parent / "economic_screen.csv"
        if not economic_path.exists():
            raise FileNotFoundError(f"{cell}: missing economic_screen.csv")
        economic = pd.read_csv(economic_path)
        required_economic = {"family", "scenario", "net_return", "screen_pass"}
        missing = required_economic.difference(economic.columns)
        if missing:
            raise ValueError(f"{cell}: economic screen missing {sorted(missing)}")
        economic["cell"] = cell
        economic["horizon_bars"] = horizon
        economic_frames.append(economic)

    predictive = pd.DataFrame(predictive_rows)
    if predictive.empty:
        raise ValueError("H22 reports contain no predictive result rows")
    if predictive.duplicated(["cell", "family"]).any():
        raise ValueError("duplicate cell/family predictive comparisons")
    expected_comparisons = len(report_paths) * len(EXPECTED_FAMILIES)
    if len(predictive) != expected_comparisons:
        raise ValueError(
            f"expected {expected_comparisons} predictive comparisons, "
            f"found {len(predictive)}"
        )
    p_values = pd.to_numeric(predictive["shift_test_p"], errors="coerce").to_numpy()
    if not np.isfinite(p_values).all():
        raise ValueError(
            "every registered cell/family must have a finite shift-test p-value; "
            "inspect degenerate or incomplete predictions instead of silently "
            "shrinking the correction family"
        )
    predictive["global_bh_q_value"] = benjamini_hochberg(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)

    economic = pd.concat(economic_frames, ignore_index=True)
    predictive_summary = (
        predictive.groupby("family", as_index=False)
        .agg(
            mean_spearman_ic=("spearman_ic", "mean"),
            positive_ic_cells=("spearman_ic", lambda values: int((values > 0).sum())),
            global_bh_significant_cells=(
                "global_bh_q_value", lambda values: int((values < 0.05).sum())
            ),
            global_by_significant_cells=(
                "global_by_q_value", lambda values: int((values < 0.05).sum())
            ),
            mean_global_q=("global_bh_q_value", "mean"),
            mean_positive_fold_fraction=("positive_fold_fraction", "mean"),
        )
    )
    economic_summary = (
        economic.groupby(["family", "scenario"], as_index=False)
        .agg(
            mean_net_return=("net_return", "mean"),
            positive_net_cells=("net_return", lambda values: int((values > 0).sum())),
            screen_pass_cells=("screen_pass", "sum"),
        )
    )

    destination.mkdir(parents=True, exist_ok=True)
    predictive.to_csv(destination / "predictive_results.csv", index=False)
    predictive_summary.to_csv(destination / "predictive_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(destination / "paired_comparisons.csv", index=False)
    economic.to_csv(destination / "economic_results.csv", index=False)
    economic_summary.to_csv(destination / "economic_summary.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(destination / "cell_manifest.csv", index=False)

    summary = {
        "status": "completed",
        "report_count": len(report_paths),
        "cell_count": len(seen_cells),
        "predictive_comparison_count": len(predictive),
        "finite_p_value_count": int(np.isfinite(p_values).sum()),
        "global_bh_significant_count": int((predictive["global_bh_q_value"] < 0.05).sum()),
        "global_by_significant_count": int((predictive["global_by_q_value"] < 0.05).sum()),
        "minimum_global_bh_q_value": float(predictive["global_bh_q_value"].min()),
        "minimum_global_by_q_value": float(predictive["global_by_q_value"].min()),
        "economic_result_rows": len(economic),
        "cell_identifiers": sorted(seen_cells),
        "data_fingerprints": {row["cell"]: row["data_sha256"] for row in cell_rows},
        "interpretation_boundary": (
            "Global BH covers only the complete ALPHA-004 artifact grid supplied "
            "to this aggregator. It does not account for unregistered research "
            "variants, other hypothesis families, or researcher degrees of freedom. "
            "Cell-local q-values are descriptive and must not be used for family-wide claims."
        ),
    }
    with (destination / "aggregate_report.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply one BH correction across the complete ALPHA-004 H22 grid."
    )
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/h22_aggregate")
    parser.add_argument("--expected-reports", type=int, default=8)
    args = parser.parse_args()
    print(aggregate_h22_artifacts(
        Path(args.artifacts_dir),
        Path(args.output_dir),
        expected_report_count=args.expected_reports,
    ))


if __name__ == "__main__":
    main()

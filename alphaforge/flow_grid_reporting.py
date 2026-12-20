"""Suite-wide inference aggregation for the ALPHA-002/003 flow studies."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli


EXPECTED_FAMILIES = {
    "baseline",
    "linear_flow",
    "H21_tail_conditioned_flow",
    "H22_asymmetric_regime_impact",
    "H23_lagged_flow_transmission",
}
EXPECTED_SCENARIOS = {"optimistic", "base", "stressed"}


def aggregate_flow_grid(
    artifacts_dir: str | Path,
    output_dir: str | Path,
    *,
    study_id: str,
    expected_report_count: int,
    expected_horizon_counts: dict[int, int],
) -> dict:
    """Apply one BH correction across every cell and family in a frozen grid.

    Cell-local BH values are retained as diagnostics. The global q-value is
    adjusted once across all cell × hypothesis p-values. Missing or malformed
    results fail closed rather than silently shrinking the search family.
    """
    if study_id not in {"ALPHA-002", "ALPHA-003"}:
        raise ValueError("study_id must be ALPHA-002 or ALPHA-003")
    if expected_report_count < 1 or not expected_horizon_counts:
        raise ValueError("the expected grid must contain at least one report")
    if sum(expected_horizon_counts.values()) != expected_report_count:
        raise ValueError("horizon counts must sum to expected_report_count")

    root = Path(artifacts_dir)
    destination = Path(output_dir)
    report_paths = sorted(root.rglob("research_report.json"))
    if len(report_paths) != expected_report_count:
        raise ValueError(
            f"{study_id}: expected {expected_report_count} reports, "
            f"found {len(report_paths)}"
        )

    predictive_rows: list[dict] = []
    economic_frames: list[pd.DataFrame] = []
    cell_manifest: list[dict] = []
    seen_cells: set[str] = set()
    horizon_counts: dict[int, int] = {}
    expected_economic = {
        (family, scenario)
        for family in EXPECTED_FAMILIES
        for scenario in EXPECTED_SCENARIOS
    }

    for report_path in report_paths:
        cell = report_path.parent.name
        if cell in seen_cells:
            raise ValueError(f"{study_id}: duplicate cell identifier {cell}")
        seen_cells.add(cell)
        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        if report.get("status") != "completed":
            raise ValueError(f"{cell}: research report did not complete")

        horizon = report.get("horizon_bars")
        delay = report.get("execution_delay_bars")
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
            raise ValueError(f"{cell}: invalid horizon_bars")
        if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
            raise ValueError(f"{cell}: invalid execution_delay_bars")
        horizon_counts[horizon] = horizon_counts.get(horizon, 0) + 1

        provenance = report.get("data_provenance")
        if not isinstance(provenance, dict):
            raise TypeError(f"{cell}: data_provenance must be a mapping")
        digest = provenance.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"{cell}: invalid SHA-256 data fingerprint")
        if provenance.get("forecast_horizon_bars") != horizon:
            raise ValueError(f"{cell}: report/provenance horizon mismatch")
        if provenance.get("execution_delay_bars") != delay:
            raise ValueError(f"{cell}: report/provenance delay mismatch")
        if not isinstance(provenance.get("trade_rows"), int) or provenance["trade_rows"] < 1:
            raise ValueError(f"{cell}: invalid provenance trade_rows")
        if not isinstance(provenance.get("bar_seconds"), int) or provenance["bar_seconds"] < 1:
            raise ValueError(f"{cell}: invalid provenance bar_seconds")
        for key in ("timestamp_min_utc", "timestamp_max_utc"):
            if not isinstance(provenance.get(key), str) or not provenance[key]:
                raise ValueError(f"{cell}: missing provenance {key}")

        results = report.get("results")
        if not isinstance(results, list):
            raise TypeError(f"{cell}: results must be a list")
        observed_families = {
            row.get("family") for row in results if isinstance(row, dict)
        }
        if len(results) != len(EXPECTED_FAMILIES) or observed_families != EXPECTED_FAMILIES:
            raise ValueError(
                f"{cell}: expected exactly {len(EXPECTED_FAMILIES)} unique "
                f"hypothesis results; found {len(results)} rows"
            )
        for result in results:
            predictive_rows.append({
                "study": study_id,
                "cell": cell,
                "horizon_bars": horizon,
                "execution_delay_bars": delay,
                "family": result["family"],
                "spearman_ic": result.get("spearman_ic", np.nan),
                "ic_ci_lower": result.get("ic_ci_lower", np.nan),
                "ic_ci_upper": result.get("ic_ci_upper", np.nan),
                "shift_test_p": result.get("shift_test_p", np.nan),
                "cell_bh_q_value": result.get("bh_q_value", np.nan),
                "observations": result.get("observations", 0),
                "fold_count": result.get("fold_count", 0),
                "positive_fold_fraction": result.get("positive_fold_fraction", np.nan),
            })

        economic_path = report_path.parent / "economic_screen.csv"
        if not economic_path.exists():
            raise FileNotFoundError(f"{cell}: missing economic_screen.csv")
        economic = pd.read_csv(economic_path)
        required = {"family", "scenario", "net_return", "screen_pass"}
        missing = required.difference(economic.columns)
        if missing:
            raise ValueError(f"{cell}: economic screen missing {sorted(missing)}")
        observed_economic = set(zip(
            economic["family"].astype(str), economic["scenario"].astype(str)
        ))
        if (
            len(economic) != len(expected_economic)
            or observed_economic != expected_economic
            or economic.duplicated(["family", "scenario"]).any()
        ):
            raise ValueError(
                f"{cell}: expected exactly {len(expected_economic)} unique "
                "family/scenario economic rows"
            )
        net_returns = pd.to_numeric(economic["net_return"], errors="coerce")
        if not np.isfinite(net_returns.to_numpy(dtype=float)).all():
            raise ValueError(f"{cell}: economic net_return must be finite")
        if economic["screen_pass"].isna().any():
            raise ValueError(f"{cell}: economic screen_pass contains missing values")
        economic["net_return"] = net_returns
        economic["cell"] = cell
        economic["horizon_bars"] = horizon
        economic_frames.append(economic)

        cell_manifest.append({
            "cell": cell,
            "horizon_bars": horizon,
            "execution_delay_bars": delay,
            "data_sha256": digest,
            "trade_rows": provenance["trade_rows"],
            "timestamp_min_utc": provenance["timestamp_min_utc"],
            "timestamp_max_utc": provenance["timestamp_max_utc"],
            "bar_seconds": provenance["bar_seconds"],
        })

    if horizon_counts != expected_horizon_counts:
        raise ValueError(
            f"{study_id}: expected horizon counts {expected_horizon_counts}, "
            f"found {horizon_counts}"
        )

    predictive = pd.DataFrame(predictive_rows)
    expected_comparisons = expected_report_count * len(EXPECTED_FAMILIES)
    if len(predictive) != expected_comparisons:
        raise ValueError(
            f"{study_id}: expected {expected_comparisons} comparisons, "
            f"found {len(predictive)}"
        )
    if predictive.duplicated(["cell", "family"]).any():
        raise ValueError(f"{study_id}: duplicate cell/family comparisons")

    p_values = pd.to_numeric(
        predictive["shift_test_p"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(p_values).all():
        raise ValueError(
            f"{study_id}: every registered test needs a finite p-value; "
            "global BH must not silently omit comparisons"
        )
    predictive["global_bh_q_value"] = benjamini_hochberg(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)

    economic = pd.concat(economic_frames, ignore_index=True)
    predictive_summary = (
        predictive.groupby("family", as_index=False)
        .agg(
            mean_spearman_ic=("spearman_ic", "mean"),
            positive_ic_cells=("spearman_ic", lambda values: int((values > 0).sum())),
            best_global_q=("global_bh_q_value", "min"),
            mean_global_q=("global_bh_q_value", "mean"),
            best_global_by_q=("global_by_q_value", "min"),
            mean_global_by_q=("global_by_q_value", "mean"),
            mean_global_by_q=("global_by_q_value", "mean"),
            globally_significant_cells=(
                "global_bh_q_value", lambda values: int((values < 0.05).sum())
            ),
            global_by_significant_cells=(
                "global_by_q_value", lambda values: int((values < 0.05).sum())
            ),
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
    economic.to_csv(destination / "economic_results.csv", index=False)
    economic_summary.to_csv(destination / "economic_summary.csv", index=False)
    pd.DataFrame(cell_manifest).to_csv(destination / "cell_manifest.csv", index=False)

    summary = {
        "status": "completed",
        "study_id": study_id,
        "report_count": len(report_paths),
        "cell_count": len(seen_cells),
        "horizon_counts": {str(k): v for k, v in sorted(horizon_counts.items())},
        "predictive_comparison_count": len(predictive),
        "finite_p_value_count": int(np.isfinite(p_values).sum()),
        "global_bh_significant_count": int((predictive["global_bh_q_value"] < 0.05).sum()),
        "global_by_significant_count": int((predictive["global_by_q_value"] < 0.05).sum()),
        "minimum_global_bh_q_value": float(predictive["global_bh_q_value"].min()),
        "minimum_global_by_q_value": float(predictive["global_by_q_value"].min()),
        "minimum_raw_p_value": float(np.min(p_values)),
        "minimum_global_q_value": float(predictive["global_bh_q_value"].min()),
        "economic_result_rows": len(economic),
        "cell_identifiers": sorted(seen_cells),
        "data_fingerprints": {
            row["cell"]: row["data_sha256"] for row in cell_manifest
        },
        "interpretation_boundary": (
            f"Global BH covers only the frozen {study_id} artifact grid. "
            "It does not correct for unregistered variants, other hypothesis "
            "families, or researcher degrees of freedom. These retrospective "
            "replications remain exploratory."
        ),
    }
    with (destination / "aggregate_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    return summary

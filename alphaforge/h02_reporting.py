"""Aggregate H02 reports with fail-closed suite-wide inference checks."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli


EXPECTED_FAMILIES = {"momentum", "flow", "entropy", "interaction"}
EXPECTED_MODELS = {"ridge", "hist_gradient_boosting"}
EXPECTED_BASELINES = {"momentum", "flow"}
EXPECTED_SCENARIOS = {"optimistic", "base", "stressed"}
EXPECTED_REPORT_COUNT = 12


def _validate_report(report: dict, cell: str) -> tuple[int, int, str, dict]:
    if report.get("status") != "completed":
        raise ValueError(f"{cell}: research report did not complete")

    horizon = report.get("horizon_bars")
    delay = report.get("execution_delay_bars")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"{cell}: invalid horizon_bars")
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
        raise ValueError(f"{cell}: invalid execution_delay_bars")

    provenance = report.get("data_provenance")
    if not isinstance(provenance, dict):
        raise TypeError(f"{cell}: data_provenance must be a mapping")
    digest = provenance.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{cell}: missing valid SHA-256 data fingerprint")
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

    return horizon, delay, digest, provenance


def aggregate_h02_artifacts(
    artifacts_dir: str | Path,
    output_dir: str | Path,
    *,
    expected_report_count: int | None = EXPECTED_REPORT_COUNT,
) -> dict:
    """Combine all H02 cells and apply BH once across every registered test.

    The expected ALPHA-005 family is 12 asset-period-horizon cells, each with
    four feature families × two models (96 predictive comparisons). Every
    p-value and every economic screen row is required; incomplete artifacts
    fail rather than silently shrinking the inferential family.
    """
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
    cell_rows: list[dict] = []
    seen_cells: set[str] = set()
    expected_pairs = {
        (family, model)
        for family in EXPECTED_FAMILIES
        for model in EXPECTED_MODELS
    }
    expected_economic = {
        (family, model, baseline, scenario)
        for family, model in expected_pairs
        for baseline in EXPECTED_BASELINES
        for scenario in EXPECTED_SCENARIOS
    }

    for report_path in report_paths:
        cell = report_path.parent.name
        if cell in seen_cells:
            raise ValueError(f"duplicate H02 cell identifier: {cell}")
        seen_cells.add(cell)

        with report_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        horizon, delay, digest, provenance = _validate_report(report, cell)

        results = report.get("results")
        if not isinstance(results, list):
            raise TypeError(f"{cell}: results must be a list")
        observed_pairs = {
            (row.get("family"), row.get("model"))
            for row in results
            if isinstance(row, dict)
        }
        if len(results) != len(expected_pairs) or observed_pairs != expected_pairs:
            raise ValueError(
                f"{cell}: expected exactly {len(expected_pairs)} unique "
                f"family/model comparisons; found {len(results)} rows and "
                f"{len(observed_pairs)} unique pairs"
            )

        cell_rows.append({
            "cell": cell,
            "horizon_bars": horizon,
            "execution_delay_bars": delay,
            "data_sha256": digest,
            "trade_rows": provenance["trade_rows"],
            "timestamp_min_utc": provenance["timestamp_min_utc"],
            "timestamp_max_utc": provenance["timestamp_max_utc"],
            "bar_seconds": provenance["bar_seconds"],
        })

        for result in results:
            predictive_rows.append({
                "cell": cell,
                "horizon_bars": horizon,
                "execution_delay_bars": delay,
                "family": result["family"],
                "model": result["model"],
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
        required_columns = {
            "family", "model", "comparison_baseline", "scenario",
            "net_return", "total_turnover", "screen_pass",
        }
        missing = required_columns.difference(economic.columns)
        if missing:
            raise ValueError(f"{cell}: economic screen missing {sorted(missing)}")
        observed_economic = set(zip(
            economic["family"].astype(str),
            economic["model"].astype(str),
            economic["comparison_baseline"].astype(str),
            economic["scenario"].astype(str),
        ))
        if (
            len(economic) != len(expected_economic)
            or observed_economic != expected_economic
            or economic.duplicated([
                "family", "model", "comparison_baseline", "scenario"
            ]).any()
        ):
            raise ValueError(
                f"{cell}: expected exactly {len(expected_economic)} unique "
                "family/model/baseline/scenario economic rows"
            )
        for column in ("net_return", "total_turnover"):
            numeric = pd.to_numeric(economic[column], errors="coerce")
            if not np.isfinite(numeric.to_numpy(dtype=float)).all():
                raise ValueError(f"{cell}: economic {column} must be finite")
            economic[column] = numeric
        if economic["screen_pass"].isna().any():
            raise ValueError(f"{cell}: economic screen_pass contains missing values")
        economic["cell"] = cell
        economic["horizon_bars"] = horizon
        economic_frames.append(economic)

    predictive = pd.DataFrame(predictive_rows)
    expected_comparisons = len(report_paths) * len(expected_pairs)
    if len(predictive) != expected_comparisons:
        raise ValueError(
            f"expected {expected_comparisons} predictive comparisons, "
            f"found {len(predictive)}"
        )
    if predictive.duplicated(["cell", "family", "model"]).any():
        raise ValueError("duplicate cell/family/model predictive comparisons")

    p_values = pd.to_numeric(
        predictive["shift_test_p"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(p_values).all():
        raise ValueError(
            "every registered comparison must have a finite shift-test p-value; "
            "do not silently shrink the global correction family"
        )
    predictive["global_bh_q_value"] = benjamini_hochberg(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)
    predictive["global_by_q_value"] = benjamini_yekutieli(p_values)

    economic = pd.concat(economic_frames, ignore_index=True)
    predictive_summary = (
        predictive.groupby(["family", "model"], as_index=False)
        .agg(
            mean_spearman_ic=("spearman_ic", "mean"),
            positive_ic_cells=("spearman_ic", lambda values: int((values > 0).sum())),
            globally_significant_cells=(
                "global_bh_q_value", lambda values: int((values < 0.05).sum())
            ),
            global_by_significant_cells=(
                "global_by_q_value", lambda values: int((values < 0.05).sum())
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
        "economic_screen_pass_count": int(economic.loc[
            economic["screen_pass"].astype(bool),
            ["cell", "family", "model", "comparison_baseline"],
        ].drop_duplicates().shape[0]),
        "cell_identifiers": sorted(seen_cells),
        "data_fingerprints": {
            row["cell"]: row["data_sha256"] for row in cell_rows
        },
        "interpretation_boundary": (
            "Global BH covers only the complete ALPHA-005 artifact grid supplied "
            "to this aggregator. It does not correct for unregistered variants, "
            "other hypothesis families, or researcher degrees of freedom. "
            "ALPHA-005 remains exploratory, not confirmatory."
        ),
    }
    with (destination / "aggregate_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
    return summary

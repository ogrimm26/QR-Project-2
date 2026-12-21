"""Reproducible H25 panel runner and artifact writer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import pandas as pd

from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli
from alphaforge.h25_depth_shell_suite import run_h25_depth_shell_suite
from alphaforge.h25_depth_shells import DEPTH_SHELLS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_h25_panel(path: str | Path) -> pd.DataFrame:
    """Load a CSV or Parquet H25 panel without silently coercing formats."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        try:
            panel = pd.read_csv(source)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("H25 input panel is empty") from exc
    elif suffix in {".parquet", ".pq"}:
        panel = pd.read_parquet(source)
    else:
        raise ValueError("H25 input must be a CSV or Parquet panel")
    if panel.empty:
        raise ValueError("H25 input panel is empty")
    return panel


def run_h25_from_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    horizons_bars: tuple[int, ...] = (1, 5, 10),
    n_splits: int = 5,
    min_train_bars: int = 500,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 29,
) -> dict:
    """Run H25 and persist predictions, inference tables and provenance."""
    source = Path(input_path)
    panel = load_h25_panel(source)
    predictions, report = run_h25_depth_shell_suite(
        panel,
        horizons_bars=horizons_bars,
        n_splits=n_splits,
        min_train_bars=min_train_bars,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    timestamps = pd.to_numeric(panel["decision_timestamp_ms"], errors="coerce")
    report["data_provenance"] = {
        "input_filename": source.name,
        "sha256": _sha256(source),
        "file_size_bytes": source.stat().st_size,
        "panel_rows": len(panel),
        "timestamp_min_ms": int(timestamps.min()),
        "timestamp_max_ms": int(timestamps.max()),
        "horizons_bars": list(horizons_bars),
        "n_splits": n_splits,
        "min_train_bars": min_train_bars,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "random_state": random_state,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination / "oos_predictions.csv", index=False)
    pd.DataFrame(report.get("results", [])).to_csv(
        destination / "model_summary.csv", index=False
    )
    pd.DataFrame(report.get("paired_comparisons_vs_trade_flow", [])).to_csv(
        destination / "paired_comparisons_vs_trade_flow.csv", index=False
    )
    pd.DataFrame(report.get("paired_comparisons_vs_price_quote", [])).to_csv(
        destination / "paired_comparisons_vs_price_quote.csv", index=False
    )
    with (destination / "h25_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return report


def run_h25_multi_symbol(
    input_paths: list[str | Path] | tuple[str | Path, ...],
    output_dir: str | Path,
    *,
    horizons_bars: tuple[int, ...] = (1, 5, 10),
    n_splits: int = 5,
    min_train_bars: int = 500,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 29,
) -> dict:
    """Run H25 across distinct symbols and correct the complete joint family.

    Every input is one single-symbol panel. The primary global family contains
    all five shell-versus-trade-flow comparisons across every supplied symbol
    and requested horizon. Incomplete symbol runs fail closed; they are not
    silently omitted from the multiplicity denominator.
    """
    paths = [Path(path) for path in input_paths]
    if len(paths) < 2:
        raise ValueError("multi-symbol H25 requires at least two input panels")

    predictions_by_symbol: list[pd.DataFrame] = []
    model_rows: list[dict] = []
    primary_rows: list[dict] = []
    secondary_rows: list[dict] = []
    provenance: list[dict] = []
    symbol_summaries: list[dict] = []
    seen_symbols: set[str] = set()

    for source in paths:
        panel = load_h25_panel(source)
        predictions, report = run_h25_depth_shell_suite(
            panel,
            horizons_bars=horizons_bars,
            n_splits=n_splits,
            min_train_bars=min_train_bars,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        symbol = str(report["symbol"])
        if symbol in seen_symbols:
            raise ValueError(f"duplicate H25 symbol panel: {symbol}")
        seen_symbols.add(symbol)
        if report.get("status") != "completed" or predictions.empty:
            raise ValueError(
                f"H25 run for {symbol} is incomplete; global inference aborted"
            )

        predictions_by_symbol.append(predictions)
        for row in report["results"]:
            item = dict(row)
            item["symbol"] = symbol
            item["panel_model_bh_q_value"] = item.pop("global_bh_q_value")
            item["panel_model_by_q_value"] = item.pop("global_by_q_value")
            model_rows.append(item)

        for row in report["paired_comparisons_vs_trade_flow"]:
            if not str(row["challenger"]).startswith("H25_shell_"):
                continue
            item = dict(row)
            item["symbol"] = symbol
            item["panel_bh_q_value"] = item.pop("global_bh_q_value")
            item["panel_by_q_value"] = item.pop("global_by_q_value")
            primary_rows.append(item)

        for row in report["paired_comparisons_vs_price_quote"]:
            item = dict(row)
            item["symbol"] = symbol
            secondary_rows.append(item)

        timestamps = pd.to_numeric(
            panel["decision_timestamp_ms"], errors="coerce"
        )
        provenance.append({
            "input_filename": source.name,
            "sha256": _sha256(source),
            "file_size_bytes": source.stat().st_size,
            "symbol": symbol,
            "panel_rows": len(panel),
            "timestamp_min_ms": int(timestamps.min()),
            "timestamp_max_ms": int(timestamps.max()),
        })
        symbol_summaries.append({
            "symbol": symbol,
            "status": report["status"],
            "prediction_rows": len(predictions),
            "model_horizon_summaries": report["result_count"],
            "primary_comparisons": report["primary_comparison_count"],
        })

    if len(seen_symbols) != len(paths):
        raise ValueError("each H25 input panel must represent a distinct symbol")
    if not primary_rows:
        raise ValueError("global H25 primary comparison family is empty")

    primary_p = np.asarray([row["p_value"] for row in primary_rows], dtype=float)
    if not np.isfinite(primary_p).all():
        raise ValueError("global H25 primary p-values must be finite")
    primary_bh = benjamini_hochberg(primary_p)
    primary_by = benjamini_yekutieli(primary_p)
    for row, bh, by in zip(primary_rows, primary_bh, primary_by):
        row["global_bh_q_value"] = float(bh)
        row["global_by_q_value"] = float(by)

    model_p = np.asarray([row["shift_test_p"] for row in model_rows], dtype=float)
    if not np.isfinite(model_p).all():
        raise ValueError("global H25 model p-values must be finite")
    model_bh = benjamini_hochberg(model_p)
    model_by = benjamini_yekutieli(model_p)
    for row, bh, by in zip(model_rows, model_bh, model_by):
        row["global_model_bh_q_value"] = float(bh)
        row["global_model_by_q_value"] = float(by)

    predictions = pd.concat(predictions_by_symbol, ignore_index=True)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination / "oos_predictions.csv", index=False)
    pd.DataFrame(model_rows).to_csv(
        destination / "global_model_summary.csv", index=False
    )
    pd.DataFrame(primary_rows).to_csv(
        destination / "global_primary_comparisons.csv", index=False
    )
    pd.DataFrame(secondary_rows).to_csv(
        destination / "paired_comparisons_vs_price_quote.csv", index=False
    )

    report = {
        "status": "completed",
        "hypothesis": "H25",
        "symbols": sorted(seen_symbols),
        "symbol_count": len(seen_symbols),
        "shells": [list(shell) for shell in DEPTH_SHELLS],
        "horizons_bars": sorted(int(value) for value in horizons_bars),
        "configuration": {
            "n_splits": n_splits,
            "min_train_bars": min_train_bars,
            "n_bootstrap": n_bootstrap,
            "n_permutations": n_permutations,
            "random_state": random_state,
        },
        "primary_comparison_count": len(primary_rows),
        "primary_global_bh_significant": int((primary_bh < 0.05).sum()),
        "primary_global_by_significant": int((primary_by < 0.05).sum()),
        "global_model_summary_count": len(model_rows),
        "global_model_bh_significant": int((model_bh < 0.05).sum()),
        "global_model_by_significant": int((model_by < 0.05).sum()),
        "primary_inference_scope": (
            "One joint BH/BY correction across every supplied symbol × five "
            "disjoint depth shells × requested horizon paired OOS comparison "
            "versus same-venue trade_flow. This scope covers only the supplied "
            "panels and registered specifications."
        ),
        "model_inference_scope": (
            "Separate BH/BY correction across all supplied symbol × model "
            "family × requested horizon shift-test p-values."
        ),
        "symbol_summaries": symbol_summaries,
        "data_provenance": provenance,
        "limitations": [
            "The joint family includes only the supplied panels and this frozen run configuration.",
            "Additional symbols, horizons, model variants or repeated searches expand the research family.",
            "Global q-values do not replace a later untouched holdout or execution-cost validation.",
            "Synthetic fixtures validate software behaviour, not market alpha.",
        ],
    }
    with (destination / "h25_multisymbol_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return report

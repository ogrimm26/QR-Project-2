"""Reproducible H25 panel runner and artifact writer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from alphaforge.h25_depth_shell_suite import run_h25_depth_shell_suite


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
        "panel_rows": int(len(panel)),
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

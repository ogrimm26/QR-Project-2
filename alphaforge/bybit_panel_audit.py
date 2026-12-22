"""Quality audit for real Bybit microstructure panels before H25 inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.h25_depth_shells import DEPTH_SHELLS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coerce_boolean_column(values: pd.Series, *, name: str) -> pd.Series:
    """Parse explicit boolean representations; never treat non-empty strings as True."""
    def parse(value: object) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes"}:
                return True
            if normalized in {"false", "0", "no", ""}:
                return False
        raise ValueError(f"{name} must contain boolean values")

    return values.map(parse).astype(bool)


def load_microstructure_panel(path: str | Path) -> pd.DataFrame:
    """Load a CSV or Parquet panel without silently accepting other formats."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        try:
            frame = pd.read_csv(source)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("microstructure panel is empty") from exc
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(source)
    else:
        raise ValueError("panel must be a CSV or Parquet file")
    if frame.empty:
        raise ValueError("microstructure panel is empty")
    return frame


def audit_bybit_microstructure_panel(
    panel: pd.DataFrame,
    *,
    source_path: str | Path | None = None,
    expected_tolerance_ms: int | None = None,
) -> dict:
    """Summarise timestamp, coverage, book-validity and shell completeness.

    The audit does not repair, drop or impute observations. Full-day coverage
    is reported separately from regularity within the observed panel span:
    the builder currently starts and ends at the first and last trade bars.
    """
    required = {
        "symbol", "decision_timestamp_ms", "bar_seconds", "book_valid",
        "book_age_ms", "trade_bar_observed", "trade_count", "volume",
        *(
            f"depth_shell_{lower}_{upper}_imbalance"
            for lower, upper in DEPTH_SHELLS
        ),
    }
    missing = sorted(required.difference(panel.columns))
    if missing:
        raise ValueError(f"panel missing audit columns: {missing}")
    if panel.empty:
        raise ValueError("microstructure panel is empty")

    frame = panel.copy()
    normalized_symbols = frame["symbol"].astype("string").str.strip()
    symbols = set(normalized_symbols.dropna().tolist())
    if (
        len(symbols) != 1
        or normalized_symbols.isna().any()
        or normalized_symbols.eq("").any()
    ):
        raise ValueError("panel must contain exactly one non-null symbol")
    frame["symbol"] = normalized_symbols
    bar_values = pd.to_numeric(frame["bar_seconds"], errors="coerce")
    if (
        bar_values.isna().any()
        or not np.isfinite(bar_values.to_numpy(dtype=float)).all()
        or bar_values.nunique() != 1
        or (bar_values <= 0).any()
        or float(bar_values.iloc[0]) != int(bar_values.iloc[0])
    ):
        raise ValueError("bar_seconds must be one finite positive integer")
    bar_seconds = int(bar_values.iloc[0])
    step_ms = bar_seconds * 1000

    timestamps = pd.to_numeric(frame["decision_timestamp_ms"], errors="coerce")
    timestamp_values = timestamps.to_numpy(dtype=float)
    if timestamps.isna().any() or not np.isfinite(timestamp_values).all():
        raise ValueError("decision timestamps must be finite")
    if not np.equal(timestamp_values, np.floor(timestamp_values)).all():
        raise ValueError("decision timestamps must be integer milliseconds")
    frame["decision_timestamp_ms"] = timestamps.astype(np.int64)
    frame = frame.sort_values("decision_timestamp_ms", kind="mergesort").reset_index(drop=True)
    duplicate_count = int(frame["decision_timestamp_ms"].duplicated().sum())
    times = frame["decision_timestamp_ms"].to_numpy(dtype=np.int64)
    differences = np.diff(times)
    regular = bool(len(differences) == 0 or np.all(differences == step_ms))
    observed_span_rows = int((times[-1] - times[0]) // step_ms + 1)
    missing_grid_rows = max(0, observed_span_rows - len(frame)) if duplicate_count == 0 else None

    valid_book = _coerce_boolean_column(frame["book_valid"], name="book_valid")
    book_age = pd.to_numeric(frame["book_age_ms"], errors="coerce")
    finite_book_age = pd.Series(np.isfinite(book_age.to_numpy(dtype=float)), index=book_age.index)
    valid_age_missing = valid_book & ~finite_book_age
    valid_ages = book_age.loc[valid_book & finite_book_age]
    shell_columns = [
        f"depth_shell_{lower}_{upper}_imbalance"
        for lower, upper in DEPTH_SHELLS
    ]
    shell_values = frame[shell_columns].apply(pd.to_numeric, errors="coerce")
    shell_complete = np.isfinite(shell_values.to_numpy(dtype=float)).all(axis=1)
    valid_shell_complete = shell_complete & valid_book.to_numpy()

    utc_times = pd.to_datetime(frame["decision_timestamp_ms"], unit="ms", utc=True)
    frame["_utc_day"] = utc_times.dt.strftime("%Y-%m-%d")
    frame["_book_valid"] = valid_book.to_numpy()
    frame["_book_age_ms"] = book_age.to_numpy(dtype=float)
    frame["_shell_complete"] = shell_complete
    frame["_trade_observed"] = _coerce_boolean_column(
        frame["trade_bar_observed"], name="trade_bar_observed"
    )

    daily = []
    expected_per_day = 86_400 // bar_seconds if 86_400 % bar_seconds == 0 else None
    for day, group in frame.groupby("_utc_day", sort=True):
        day_valid = group["_book_valid"]
        day_ages = group.loc[day_valid, "_book_age_ms"].replace([np.inf, -np.inf], np.nan).dropna()
        day_shell = group["_shell_complete"]
        daily.append({
            "utc_date": day,
            "rows_in_observed_panel": int(len(group)),
            "fraction_of_full_utc_day_represented": (
                float(len(group) / expected_per_day) if expected_per_day else None
            ),
            "valid_book_rows": int(day_valid.sum()),
            "valid_book_fraction": float(day_valid.mean()),
            "complete_five_shell_rows": int(day_shell.sum()),
            "complete_five_shell_fraction": float(day_shell.mean()),
            "trade_observed_rows": int(group["_trade_observed"].sum()),
            "no_trade_bar_fraction": float((~group["_trade_observed"]).mean()),
            "median_valid_book_age_ms": float(day_ages.median()) if not day_ages.empty else None,
            "p99_valid_book_age_ms": float(day_ages.quantile(0.99)) if not day_ages.empty else None,
            "maximum_valid_book_age_ms": float(day_ages.max()) if not day_ages.empty else None,
        })

    warnings: list[str] = []
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate decision timestamps")
    if not regular:
        warnings.append("decision timestamps are not a complete regular bar grid")
    if valid_age_missing.any():
        warnings.append(
            f"{int(valid_age_missing.sum())} valid-book rows have missing or non-finite book age"
        )
    if not bool(valid_book.any()):
        warnings.append("no valid order-book observations")
    elif float(valid_book.mean()) < 0.95:
        warnings.append("valid-book fraction is below 95%")
    if not bool(shell_complete.any()):
        warnings.append("no rows contain all five finite depth-shell features")
    if expected_tolerance_ms is not None:
        if expected_tolerance_ms < 0:
            raise ValueError("expected_tolerance_ms must be non-negative")
        stale = valid_book & finite_book_age & (book_age > expected_tolerance_ms)
        if stale.any():
            warnings.append(
                f"{int(stale.sum())} valid-book rows exceed the "
                f"{expected_tolerance_ms} ms audit tolerance"
            )

    source = Path(source_path) if source_path is not None else None
    report = {
        "status": "completed",
        "symbol": next(iter(symbols)),
        "bar_seconds": bar_seconds,
        "panel_rows": int(len(frame)),
        "timestamp_min_ms": int(times[0]),
        "timestamp_max_ms": int(times[-1]),
        "timestamp_min_utc": utc_times.iloc[0].isoformat(),
        "timestamp_max_utc": utc_times.iloc[-1].isoformat(),
        "observed_span_expected_rows": observed_span_rows,
        "missing_rows_inside_observed_span": missing_grid_rows,
        "regular_bar_grid": regular and duplicate_count == 0,
        "duplicate_timestamp_rows": duplicate_count,
        "valid_book_rows": int(valid_book.sum()),
        "valid_book_rows_missing_or_nonfinite_age": int(valid_age_missing.sum()),
        "valid_book_fraction": float(valid_book.mean()),
        "median_valid_book_age_ms": float(valid_ages.median()) if not valid_ages.empty else None,
        "p99_valid_book_age_ms": float(valid_ages.quantile(0.99)) if not valid_ages.empty else None,
        "maximum_valid_book_age_ms": float(valid_ages.max()) if not valid_ages.empty else None,
        "complete_five_shell_rows": int(shell_complete.sum()),
        "complete_five_shell_fraction": float(shell_complete.mean()),
        "complete_five_shell_fraction_on_valid_books": (
            float(valid_shell_complete.sum() / valid_book.sum()) if valid_book.any() else None
        ),
        "daily_coverage": daily,
        "warnings": warnings,
        "h25_grid_ready": bool(regular and duplicate_count == 0),
        "source": ({
            "filename": source.name,
            "size_bytes": source.stat().st_size,
            "sha256": _sha256(source),
        } if source is not None else None),
        "interpretation": (
            "Coverage fractions are relative to a full UTC day. The builder "
            "currently spans first-to-last observed trade bars, so partial "
            "first and last days are expected and must be distinguished from "
            "missing intervals inside the observed span."
        ),
    }
    return report


def audit_bybit_panel_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    expected_tolerance_ms: int | None = None,
) -> dict:
    """Audit a saved panel and write JSON plus daily coverage CSV artifacts."""
    source = Path(input_path)
    panel = load_microstructure_panel(source)
    report = audit_bybit_microstructure_panel(
        panel,
        source_path=source,
        expected_tolerance_ms=expected_tolerance_ms,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "bybit_panel_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    pd.DataFrame(report["daily_coverage"]).to_csv(
        destination / "bybit_daily_coverage.csv", index=False
    )
    return report

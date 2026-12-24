"""H24: incremental predictive content of displayed L2 depth imbalance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.evaluation import (
    paired_oos_comparisons,
    purged_walk_forward_splits,
    summarize_oos_predictions,
)
from alphaforge.experiments import _new_model
from alphaforge.falsification import benjamini_hochberg, benjamini_yekutieli


DEFAULT_DEPTH_BANDS = (1, 5, 10, 20)
DEFAULT_HORIZONS_BARS = (1, 5, 10)


def _validate_regular_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, int, str]:
    required = {
        "symbol", "decision_timestamp_ms", "bar_seconds", "mid_price",
        "book_valid", "spread_bps", "microprice_basis_points", "book_age_ms",
        "signed_volume", "non_rpi_signed_volume", "unknown_rpi_signed_volume",
        "signed_trade_count", "trade_count", "volume",
        *(f"depth_imbalance_{band}" for band in DEFAULT_DEPTH_BANDS),
    }
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"H24 panel missing columns: {sorted(missing)}")
    if panel.empty:
        raise ValueError("H24 panel must not be empty")
    if len(panel) < 10:
        raise ValueError("H24 panel requires at least 10 regular observations")
    frame = panel.copy()
    decision_times = pd.to_numeric(
        frame["decision_timestamp_ms"], errors="coerce"
    )
    timestamp_values = decision_times.to_numpy(dtype=float)
    if decision_times.isna().any() or not np.isfinite(timestamp_values).all():
        raise ValueError("decision timestamps must be finite")
    if not np.equal(timestamp_values, np.floor(timestamp_values)).all():
        raise ValueError("decision timestamps must be integer milliseconds")
    frame["decision_timestamp_ms"] = decision_times.astype(np.int64)
    frame = frame.sort_values(
        "decision_timestamp_ms", kind="mergesort"
    ).reset_index(drop=True)
    symbols = set(frame["symbol"].dropna().astype(str).str.strip())
    if (
        len(symbols) != 1
        or frame["symbol"].isna().any()
        or frame["symbol"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("H24 run requires exactly one non-null symbol")
    bar_values = pd.to_numeric(frame["bar_seconds"], errors="coerce")
    if (
        bar_values.isna().any()
        or not np.isfinite(bar_values.to_numpy(dtype=float)).all()
        or bar_values.nunique() != 1
        or (bar_values <= 0).any()
    ):
        raise ValueError("bar_seconds must be one finite positive value")
    bar_seconds = int(bar_values.iloc[0])
    if float(bar_values.iloc[0]) != bar_seconds:
        raise ValueError("bar_seconds must be an integer")
    timestamps = pd.to_numeric(
        frame["decision_timestamp_ms"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(timestamps).all():
        raise ValueError("decision timestamps must be finite")
    if not np.equal(timestamps, np.floor(timestamps)).all():
        raise ValueError("decision timestamps must be integer milliseconds")
    if np.any(np.diff(timestamps) != bar_seconds * 1000):
        raise ValueError("H24 input must be a complete regular bar-end grid")
    if frame["decision_timestamp_ms"].duplicated().any():
        raise ValueError("H24 decision timestamps must be unique")
    frame["book_valid"] = frame["book_valid"].fillna(False).astype(bool)
    return frame, bar_seconds, next(iter(symbols))


def build_l2_imbalance_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build features using only current and prior bar-end information."""
    frame, _bar_seconds, _symbol = _validate_regular_panel(panel)
    mid = pd.to_numeric(frame["mid_price"], errors="coerce")
    log_mid = np.log(mid.where(mid > 0))
    frame["mid_return_1"] = log_mid.diff(1)
    frame["mid_return_5"] = log_mid.diff(5)
    frame["mid_return_10"] = log_mid.diff(10)
    frame["mid_volatility_10"] = frame["mid_return_1"].rolling(
        10, min_periods=10
    ).std()

    for column in (
        "signed_volume", "non_rpi_signed_volume",
        "unknown_rpi_signed_volume", "signed_trade_count",
        "trade_count", "volume",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["log_volume"] = np.log1p(frame["volume"].clip(lower=0))
    frame["log_trade_count"] = np.log1p(frame["trade_count"].clip(lower=0))
    return frame


def _feature_families(depth_bands: tuple[int, ...]) -> dict[str, list[str]]:
    price = [
        "mid_return_1", "mid_return_5", "mid_return_10",
        "mid_volatility_10", "spread_bps", "book_age_ms",
    ]
    flow = price + [
        "signed_volume", "non_rpi_signed_volume",
        "unknown_rpi_signed_volume", "signed_trade_count",
        "log_volume", "log_trade_count",
    ]
    families = {"price_quote": price, "trade_flow": flow}
    for band in depth_bands:
        families[f"H24_depth_{band}"] = flow + [
            f"depth_imbalance_{band}", "microprice_basis_points",
        ]
    return families


def run_h24_l2_imbalance_suite(
    panel: pd.DataFrame,
    *,
    depth_bands: tuple[int, ...] = DEFAULT_DEPTH_BANDS,
    horizons_bars: tuple[int, ...] = DEFAULT_HORIZONS_BARS,
    n_splits: int = 5,
    min_train_bars: int = 500,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 19,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate L2 imbalance against price and same-venue trade-flow baselines.

    The primary incremental comparison is each H24 depth family versus
    trade_flow. All models share timestamps and targets. Training labels are
    purged by the forward-return horizon, and preprocessing is fitted inside
    each training fold by the Ridge pipeline.
    """
    if (
        not depth_bands or len(set(depth_bands)) != len(depth_bands)
        or any(not isinstance(band, (int, np.integer)) for band in depth_bands)
    ):
        raise ValueError("depth_bands must be non-empty, unique integers")
    if any(band not in DEFAULT_DEPTH_BANDS for band in depth_bands):
        raise ValueError(f"depth_bands must be selected from {DEFAULT_DEPTH_BANDS}")
    if (
        not horizons_bars or len(set(horizons_bars)) != len(horizons_bars)
        or any(not isinstance(horizon, (int, np.integer)) for horizon in horizons_bars)
    ):
        raise ValueError("horizons_bars must be non-empty, unique integers")
    if any(horizon < 1 for horizon in horizons_bars):
        raise ValueError("horizons_bars must be positive")
    if n_splits < 2 or min_train_bars < 20:
        raise ValueError("n_splits must be at least 2 and min_train_bars at least 20")
    if n_bootstrap < 100 or n_permutations < 59:
        raise ValueError("use at least 100 bootstrap and 59 permutation draws")

    frame, bar_seconds, symbol = _validate_regular_panel(panel)
    features = build_l2_imbalance_features(frame)
    families = _feature_families(tuple(depth_bands))
    predictions: list[dict] = []
    fold_diagnostics: list[dict] = []

    for horizon_bars in sorted(horizons_bars):
        future_mid = features["mid_price"].shift(-horizon_bars)
        target = np.log(
            pd.to_numeric(future_mid, errors="coerce")
            / pd.to_numeric(features["mid_price"], errors="coerce")
        )
        valid_path = (
            features["book_valid"].astype(int)
            .rolling(horizon_bars + 1, min_periods=horizon_bars + 1)
            .sum()
            .shift(-horizon_bars)
            .eq(horizon_bars + 1)
        )
        target_valid = (
            valid_path.to_numpy(dtype=bool)
            & np.isfinite(target.to_numpy(dtype=float))
        )
        folds = list(purged_walk_forward_splits(
            len(features),
            n_splits=n_splits,
            embargo=horizon_bars,
        ))
        for family, columns in families.items():
            matrix = features[columns].apply(pd.to_numeric, errors="coerce")
            feature_valid = np.isfinite(matrix.to_numpy(dtype=float)).all(axis=1)
            valid = target_valid & feature_valid & features["book_valid"].to_numpy()
            for fold_id, (train_index, test_index) in enumerate(folds, start=1):
                train_index = train_index[valid[train_index]]
                test_index = test_index[valid[test_index]]
                if len(train_index) < min_train_bars or len(test_index) < 10:
                    fold_diagnostics.append({
                        "family": family,
                        "horizon_bars": horizon_bars,
                        "fold": fold_id,
                        "train_rows": len(train_index),
                        "test_rows": len(test_index),
                        "status": "insufficient_valid_rows",
                    })
                    continue
                model = _new_model("ridge")
                model.fit(
                    matrix.iloc[train_index],
                    target.iloc[train_index],
                )
                forecast = model.predict(matrix.iloc[test_index])
                for index, prediction in zip(test_index, forecast):
                    predictions.append({
                        "symbol": symbol,
                        "family": family,
                        "horizon_bars": horizon_bars,
                        "horizon_seconds": horizon_bars * bar_seconds,
                        "timestamp": int(features.iloc[index]["decision_timestamp_ms"]),
                        "prediction": float(prediction),
                        "target": float(target.iloc[index]),
                        "fold": fold_id,
                    })
                fold_diagnostics.append({
                    "family": family,
                    "horizon_bars": horizon_bars,
                    "fold": fold_id,
                    "train_rows": len(train_index),
                    "test_rows": len(test_index),
                    "status": "completed",
                })

    prediction_frame = pd.DataFrame(predictions)
    if prediction_frame.empty:
        return prediction_frame, {
            "status": "insufficient_data",
            "symbol": symbol,
            "bar_seconds": bar_seconds,
            "fold_diagnostics": fold_diagnostics,
            "limitations": [
                "No fold had sufficient valid rows for an out-of-sample prediction."
            ],
        }

    result_rows: list[dict] = []
    for horizon_bars in sorted(horizons_bars):
        subset = prediction_frame.loc[
            prediction_frame["horizon_bars"] == horizon_bars
        ]
        summaries = summarize_oos_predictions(
            subset,
            group_columns=("symbol", "family"),
            horizon=horizon_bars,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        for row in summaries:
            row["horizon_bars"] = horizon_bars
            row["horizon_seconds"] = horizon_bars * bar_seconds
            result_rows.append(row)

    expected_summary_count = len(horizons_bars) * len(families)
    if len(result_rows) != expected_summary_count:
        raise ValueError(
            "incomplete H24 model/horizon result grid: "
            f"expected {expected_summary_count}, found {len(result_rows)}"
        )
    summary_p = np.asarray(
        [row["shift_test_p"] for row in result_rows], dtype=float
    )
    if not np.isfinite(summary_p).all():
        raise ValueError("H24 model summaries must have finite shift-test p-values")
    summary_bh = benjamini_hochberg(summary_p)
    summary_by = benjamini_yekutieli(summary_p)
    for row, bh_q, by_q in zip(result_rows, summary_bh, summary_by):
        row["global_bh_q_value"] = float(bh_q)
        row["global_by_q_value"] = float(by_q)

    paired_vs_flow: list[dict] = []
    paired_vs_price: list[dict] = []
    for horizon_bars in sorted(horizons_bars):
        subset = prediction_frame.loc[
            prediction_frame["horizon_bars"] == horizon_bars
        ]
        flow_comparisons = paired_oos_comparisons(
            subset,
            baseline="trade_flow",
            horizon=horizon_bars,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        price_comparisons = paired_oos_comparisons(
            subset,
            baseline="price_quote",
            horizon=horizon_bars,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        for row in flow_comparisons:
            row["horizon_bars"] = horizon_bars
            row["horizon_seconds"] = horizon_bars * bar_seconds
            paired_vs_flow.append(row)
        for row in price_comparisons:
            row["horizon_bars"] = horizon_bars
            row["horizon_seconds"] = horizon_bars * bar_seconds
            paired_vs_price.append(row)

    primary_comparisons = [
        row for row in paired_vs_flow
        if str(row["challenger"]).startswith("H24_depth_")
    ]
    expected_primary = len(horizons_bars) * len(depth_bands)
    if len(primary_comparisons) != expected_primary:
        raise ValueError(
            "incomplete H24 paired comparison grid: "
            f"expected {expected_primary}, found {len(primary_comparisons)}"
        )
    primary_p = np.asarray(
        [row["p_value"] for row in primary_comparisons], dtype=float
    )
    if not np.isfinite(primary_p).all():
        raise ValueError("H24 paired comparisons must have finite bootstrap p-values")
    primary_bh = benjamini_hochberg(primary_p)
    primary_by = benjamini_yekutieli(primary_p)
    for row, bh_q, by_q in zip(primary_comparisons, primary_bh, primary_by):
        row["global_bh_q_value"] = float(bh_q)
        row["global_by_q_value"] = float(by_q)

    diagnostics = {
        "panel_rows": len(frame),
        "valid_book_share": float(frame["book_valid"].mean()),
        "trade_bar_observed_share": (
            float(frame["trade_bar_observed"].mean())
            if "trade_bar_observed" in frame else None
        ),
        "median_book_age_ms": float(frame["book_age_ms"].median()),
        "mean_spread_bps": float(frame["spread_bps"].mean()),
        "mean_depth_imbalance": {
            str(band): float(frame[f"depth_imbalance_{band}"].mean())
            for band in depth_bands
        },
    }
    report = {
        "status": "completed",
        "hypothesis": "H24",
        "symbol": symbol,
        "bar_seconds": bar_seconds,
        "horizons_bars": sorted(horizons_bars),
        "depth_bands": list(depth_bands),
        "model_families": list(families),
        "result_count": len(result_rows),
        "primary_comparison_count": len(primary_comparisons),
        "primary_global_bh_significant": int((primary_bh < 0.05).sum()),
        "primary_global_by_significant": int((primary_by < 0.05).sum()),
        "global_model_bh_significant": int((summary_bh < 0.05).sum()),
        "global_model_by_significant": int((summary_by < 0.05).sum()),
        "feature_diagnostics": diagnostics,
        "fold_diagnostics": fold_diagnostics,
        "results": result_rows,
        "paired_comparisons_vs_trade_flow": paired_vs_flow,
        "paired_comparisons_vs_price_quote": paired_vs_price,
        "primary_inference_scope": (
            "Benjamini-Hochberg and Benjamini-Yekutieli cover the complete "
            "depth-band × horizon paired OOS comparison grid versus trade_flow "
            "for this symbol and panel. Multi-symbol studies must aggregate "
            "all symbol-level p-values before making cross-symbol claims."
        ),
        "limitations": [
            "The L2 book is aggregate displayed depth, not individual-order L3.",
            "RPI prints are separated, but RPI liquidity is absent from the standard book.",
            "The model is predictive diagnostics only; no execution or capacity claim is made.",
            "A 1-second sampled book cannot identify sub-second queue dynamics.",
            "This prototype requires a complete regular bar-end panel and has no empirical result until real archives are processed.",
        ],
    }
    return prediction_frame, report

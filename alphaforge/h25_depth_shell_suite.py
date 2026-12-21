"""H25: disjoint depth-shell alpha discovery and matched OOS evaluation."""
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
from alphaforge.h25_depth_shells import DEPTH_SHELLS


_FLOW_COLUMNS = (
    "signed_volume", "non_rpi_signed_volume",
    "unknown_rpi_signed_volume", "signed_trade_count",
    "trade_count", "volume",
)
_PRICE_COLUMNS = (
    "mid_return_1", "mid_return_5", "mid_return_10",
    "mid_volatility_10", "spread_bps", "book_age_ms",
)


def _validate_h25_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, int, str]:
    required = {
        "symbol", "decision_timestamp_ms", "bar_seconds", "mid_price",
        "book_valid", "spread_bps", "microprice_basis_points", "book_age_ms",
        *_FLOW_COLUMNS,
        *(
            f"depth_shell_{lower}_{upper}_imbalance"
            for lower, upper in DEPTH_SHELLS
        ),
    }
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"H25 panel missing columns: {sorted(missing)}")
    if panel.empty or len(panel) < 20:
        raise ValueError("H25 panel requires at least 20 observations")
    frame = panel.copy()
    timestamp = pd.to_numeric(frame["decision_timestamp_ms"], errors="coerce")
    values = timestamp.to_numpy(dtype=float)
    if timestamp.isna().any() or not np.isfinite(values).all():
        raise ValueError("H25 decision timestamps must be finite")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("H25 decision timestamps must be integer milliseconds")
    frame["decision_timestamp_ms"] = timestamp.astype(np.int64)
    frame = frame.sort_values("decision_timestamp_ms", kind="mergesort").reset_index(drop=True)
    if frame["decision_timestamp_ms"].duplicated().any():
        raise ValueError("H25 decision timestamps must be unique")
    symbols = set(frame["symbol"].dropna().astype(str))
    if len(symbols) != 1:
        raise ValueError("H25 run requires exactly one symbol")
    bar_values = pd.to_numeric(frame["bar_seconds"], errors="coerce")
    if (
        bar_values.isna().any()
        or not np.isfinite(bar_values.to_numpy(dtype=float)).all()
        or bar_values.nunique() != 1
        or (bar_values <= 0).any()
        or float(bar_values.iloc[0]) != int(bar_values.iloc[0])
    ):
        raise ValueError("H25 bar_seconds must be one finite positive integer")
    bar_seconds = int(bar_values.iloc[0])
    times = frame["decision_timestamp_ms"].to_numpy(dtype=np.int64)
    if np.any(np.diff(times) != bar_seconds * 1000):
        raise ValueError("H25 input must be a complete regular bar-end grid")
    frame["book_valid"] = frame["book_valid"].fillna(False).astype(bool)
    return frame, bar_seconds, next(iter(symbols))


def build_h25_alpha_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build causal return/flow controls and preserve disjoint shell inputs."""
    frame, _, _ = _validate_h25_panel(panel)
    mid = pd.to_numeric(frame["mid_price"], errors="coerce")
    log_mid = np.log(mid.where(mid > 0))
    frame["mid_return_1"] = log_mid.diff(1)
    frame["mid_return_5"] = log_mid.diff(5)
    frame["mid_return_10"] = log_mid.diff(10)
    frame["mid_volatility_10"] = frame["mid_return_1"].rolling(
        10, min_periods=10
    ).std()
    for column in _FLOW_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["log_volume"] = np.log1p(frame["volume"].clip(lower=0))
    frame["log_trade_count"] = np.log1p(frame["trade_count"].clip(lower=0))
    return frame


def run_h25_depth_shell_suite(
    panel: pd.DataFrame,
    *,
    horizons_bars: tuple[int, ...] = (1, 5, 10),
    n_splits: int = 5,
    min_train_bars: int = 500,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 29,
) -> tuple[pd.DataFrame, dict]:
    """Test each disjoint shell against matched price and trade-flow baselines.

    Each model uses identical outer folds and targets. Forward labels are
    purged by their horizon. The confirmatory comparison family is all five
    shell families multiplied by all requested horizons, versus trade_flow.
    """
    if (
        not horizons_bars
        or len(set(horizons_bars)) != len(horizons_bars)
        or any(not isinstance(h, (int, np.integer)) or h < 1 for h in horizons_bars)
    ):
        raise ValueError("horizons_bars must contain unique positive integers")
    if n_splits < 2 or min_train_bars < 20:
        raise ValueError("n_splits must be at least 2 and min_train_bars at least 20")
    if n_bootstrap < 100 or n_permutations < 59:
        raise ValueError("use at least 100 bootstrap and 59 permutation draws")

    frame, bar_seconds, symbol = _validate_h25_panel(panel)
    features = build_h25_alpha_features(frame)
    price_features = list(_PRICE_COLUMNS)
    flow_features = price_features + [
        "signed_volume", "non_rpi_signed_volume",
        "unknown_rpi_signed_volume", "signed_trade_count",
        "log_volume", "log_trade_count",
    ]
    families = {"price_quote": price_features, "trade_flow": flow_features}
    for lower, upper in DEPTH_SHELLS:
        families[f"H25_shell_{lower}_{upper}"] = flow_features + [
            f"depth_shell_{lower}_{upper}_imbalance",
            "microprice_basis_points",
        ]

    prediction_rows: list[dict] = []
    fold_diagnostics: list[dict] = []
    for horizon in sorted(horizons_bars):
        future_mid = pd.to_numeric(features["mid_price"], errors="coerce").shift(-horizon)
        current_mid = pd.to_numeric(features["mid_price"], errors="coerce")
        target = np.log(future_mid / current_mid)
        valid_path = (
            features["book_valid"].astype(int)
            .rolling(horizon + 1, min_periods=horizon + 1)
            .sum().shift(-horizon).eq(horizon + 1)
        )
        target_valid = (
            valid_path.to_numpy(dtype=bool)
            & np.isfinite(target.to_numpy(dtype=float))
        )
        folds = list(purged_walk_forward_splits(
            len(features), n_splits=n_splits, embargo=horizon
        ))
        for family, columns in families.items():
            matrix = features[columns].apply(pd.to_numeric, errors="coerce")
            feature_valid = np.isfinite(matrix.to_numpy(dtype=float)).all(axis=1)
            valid = target_valid & feature_valid & features["book_valid"].to_numpy()
            for fold, (train_idx, test_idx) in enumerate(folds, start=1):
                train_idx = train_idx[valid[train_idx]]
                test_idx = test_idx[valid[test_idx]]
                if len(train_idx) < min_train_bars or len(test_idx) < 10:
                    fold_diagnostics.append({
                        "family": family, "horizon_bars": horizon, "fold": fold,
                        "train_rows": len(train_idx), "test_rows": len(test_idx),
                        "status": "insufficient_valid_rows",
                    })
                    continue
                model = _new_model("ridge")
                model.fit(matrix.iloc[train_idx], target.iloc[train_idx])
                forecast = model.predict(matrix.iloc[test_idx])
                for index, prediction in zip(test_idx, forecast):
                    prediction_rows.append({
                        "symbol": symbol, "family": family,
                        "horizon_bars": int(horizon),
                        "horizon_seconds": int(horizon * bar_seconds),
                        "timestamp": int(features.iloc[index]["decision_timestamp_ms"]),
                        "prediction": float(prediction),
                        "target": float(target.iloc[index]), "fold": fold,
                    })
                fold_diagnostics.append({
                    "family": family, "horizon_bars": horizon, "fold": fold,
                    "train_rows": len(train_idx), "test_rows": len(test_idx),
                    "status": "completed",
                })

    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        return predictions, {
            "status": "insufficient_data", "hypothesis": "H25",
            "symbol": symbol, "bar_seconds": bar_seconds,
            "fold_diagnostics": fold_diagnostics,
            "limitations": ["No fold had enough valid observations for OOS scoring."],
        }

    summaries: list[dict] = []
    paired_flow: list[dict] = []
    paired_price: list[dict] = []
    for horizon in sorted(horizons_bars):
        subset = predictions.loc[predictions["horizon_bars"] == horizon]
        for row in summarize_oos_predictions(
            subset, group_columns=("symbol", "family"), horizon=horizon,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations,
            random_state=random_state,
        ):
            row["horizon_bars"] = int(horizon)
            row["horizon_seconds"] = int(horizon * bar_seconds)
            summaries.append(row)
        for baseline, destination in (
            ("trade_flow", paired_flow), ("price_quote", paired_price)
        ):
            comparisons = paired_oos_comparisons(
                subset, baseline=baseline, horizon=horizon,
                n_bootstrap=n_bootstrap, random_state=random_state,
            )
            for row in comparisons:
                row["horizon_bars"] = int(horizon)
                row["horizon_seconds"] = int(horizon * bar_seconds)
                destination.append(row)

    expected_summary = len(families) * len(horizons_bars)
    if len(summaries) != expected_summary:
        raise ValueError(
            f"incomplete H25 summary grid: expected {expected_summary}, found {len(summaries)}"
        )
    summary_p = np.asarray([row["shift_test_p"] for row in summaries], dtype=float)
    if not np.isfinite(summary_p).all():
        raise ValueError("H25 summary p-values must be finite")
    summary_bh = benjamini_hochberg(summary_p)
    summary_by = benjamini_yekutieli(summary_p)
    for row, bh, by in zip(summaries, summary_bh, summary_by):
        row["global_bh_q_value"] = float(bh)
        row["global_by_q_value"] = float(by)

    primary = [
        row for row in paired_flow
        if str(row["challenger"]).startswith("H25_shell_")
    ]
    expected_primary = len(DEPTH_SHELLS) * len(horizons_bars)
    if len(primary) != expected_primary:
        raise ValueError(
            f"incomplete H25 primary comparison grid: expected {expected_primary}, "
            f"found {len(primary)}"
        )
    primary_p = np.asarray([row["p_value"] for row in primary], dtype=float)
    if not np.isfinite(primary_p).all():
        raise ValueError("H25 paired comparison p-values must be finite")
    primary_bh = benjamini_hochberg(primary_p)
    primary_by = benjamini_yekutieli(primary_p)
    for row, bh, by in zip(primary, primary_bh, primary_by):
        row["global_bh_q_value"] = float(bh)
        row["global_by_q_value"] = float(by)

    report = {
        "status": "completed", "hypothesis": "H25",
        "symbol": symbol, "bar_seconds": bar_seconds,
        "horizons_bars": sorted(int(h) for h in horizons_bars),
        "shells": [list(shell) for shell in DEPTH_SHELLS],
        "model_families": list(families),
        "result_count": len(summaries),
        "primary_comparison_count": len(primary),
        "primary_global_bh_significant": int((primary_bh < 0.05).sum()),
        "primary_global_by_significant": int((primary_by < 0.05).sum()),
        "global_model_bh_significant": int((summary_bh < 0.05).sum()),
        "global_model_by_significant": int((summary_by < 0.05).sum()),
        "fold_diagnostics": fold_diagnostics,
        "results": summaries,
        "paired_comparisons_vs_trade_flow": paired_flow,
        "paired_comparisons_vs_price_quote": paired_price,
        "primary_inference_scope": (
            "BY/BH cover all five disjoint shell × requested horizon paired "
            "OOS comparisons versus same-venue trade_flow for this symbol/panel. "
            "Multi-symbol claims require joint correction across all symbols."
        ),
        "limitations": [
            "Aggregate L2 depth is not individual-order L3 or queue position.",
            "RPI prints are separated, but RPI liquidity is absent from the standard book.",
            "A sampled book cannot identify sub-second queue dynamics.",
            "This is predictive diagnostics, not execution, capacity or profitability evidence.",
            "The shell × horizon family is not repository-wide until combined with all preregistered H25 assets/specifications.",
        ],
    }
    return predictions, report

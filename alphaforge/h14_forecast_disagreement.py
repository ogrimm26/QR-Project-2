"""H14: Forecast disagreement as a market timing / uncertainty feature."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import (
    paired_oos_comparisons,
    purged_walk_forward_splits,
    summarize_oos_predictions,
)
from alphaforge.features import daily_features, forward_return


def _models(seed: int):
    return [
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=5,
                l2_regularization=2.0,
                random_state=seed,
            ),
        ),
    ]


def run_forecast_disagreement_experiment(
    bars: pd.DataFrame,
    horizon: int = 5,
    n_splits: int = 5,
    min_train: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Compare equal-weight forecasts with training-calibrated disagreement timing.

    Each fold reserves a chronological calibration tail inside its training
    sample. The calibration models are trained strictly before that tail with
    an additional label-horizon purge. Their forecast disagreement sets the
    scale applied to test disagreement. Final models are then refit on the full
    fold training sample. This avoids using in-sample model disagreement as a
    pseudo-calibration distribution.
    """
    if horizon < 1 or n_splits < 1 or min_train < 50:
        raise ValueError("invalid horizon, folds or minimum training size")
    frame = daily_features(bars)
    columns = [
        "log_return", "realised_vol_20", "range_pct",
        "amihud_proxy", "volume_surprise", "liquidity_volatility",
    ]
    frame["target"] = forward_return(frame["close"], horizon)
    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}

    rows = []
    calibration_records = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        fit = train.dropna(subset=["target"])
        valid = test.dropna(subset=["target"])
        if len(fit) < min_train or valid.empty:
            continue

        calibration_size = max(10, min(50, len(fit) // 5))
        calibration_start = len(fit) - calibration_size
        calibration_train_stop = calibration_start - horizon
        scale = 1.0
        calibrated = False
        if calibration_train_stop >= max(30, min_train // 2):
            calibration_train = fit.iloc[:calibration_train_stop]
            calibration_valid = fit.iloc[calibration_start:]
            calibration_models = _models(fold)
            calibration_forecasts = []
            for model in calibration_models:
                model.fit(calibration_train[columns], calibration_train["target"])
                calibration_forecasts.append(
                    model.predict(calibration_valid[columns])
                )
            calibration_disagreement = np.std(
                np.vstack(calibration_forecasts), axis=0, ddof=0
            )
            candidate_scale = float(np.nanmedian(calibration_disagreement))
            if np.isfinite(candidate_scale) and candidate_scale > 1e-12:
                scale = candidate_scale
                calibrated = True

        models = _models(fold)
        fold_predictions = []
        for model in models:
            model.fit(fit[columns], fit["target"])
            fold_predictions.append(model.predict(valid[columns]))
        matrix = np.vstack(fold_predictions)
        mean_prediction = matrix.mean(axis=0)
        disagreement = matrix.std(axis=0, ddof=0) / scale
        calibration_records.append({
            "fold": fold,
            "calibration_observations": (
                calibration_size if calibrated else 0
            ),
            "calibration_scale": scale,
            "calibrated": calibrated,
        })
        for ts, mean, spread, actual in zip(
            valid.index, mean_prediction, disagreement, valid["target"]
        ):
            rows.append({
                "timestamp": ts,
                "fold": fold,
                "prediction": float(mean),
                "disagreement": float(spread),
                "target": float(actual),
                "confidence_weight": float(1.0 / (1.0 + spread)),
            })

    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    predictions["weighted_prediction"] = (
        predictions["prediction"] * predictions["confidence_weight"]
    )
    long_predictions = pd.concat([
        predictions[["timestamp", "fold", "prediction", "target"]]
        .rename(columns={"prediction": "prediction"})
        .assign(family="ensemble_mean"),
        predictions[["timestamp", "fold", "weighted_prediction", "target"]]
        .rename(columns={"weighted_prediction": "prediction"})
        .assign(family="confidence_weighted"),
    ], ignore_index=True)
    results = summarize_oos_predictions(
        long_predictions, horizon=horizon, n_bootstrap=300,
        n_permutations=499, random_state=19,
    )
    paired = paired_oos_comparisons(
        long_predictions, baseline="ensemble_mean", horizon=horizon,
        n_bootstrap=300, random_state=19,
    )
    disagreement_ic = spearmanr(
        predictions["disagreement"], predictions["target"].abs()
    ).statistic
    return predictions, {
        "status": "completed",
        "observations": n,
        "results": results,
        "paired_comparisons_vs_ensemble_mean": paired,
        "disagreement_abs_return_ic": (
            float(disagreement_ic) if np.isfinite(disagreement_ic) else np.nan
        ),
        "calibration_by_fold": calibration_records,
        "note": "Two-model disagreement remains a fragile uncertainty proxy; calibration scale is chronological and training-only, not a calibrated predictive distribution.",
    }

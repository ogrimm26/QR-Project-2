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

from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.features import daily_features, forward_return


def run_forecast_disagreement_experiment(
    bars: pd.DataFrame, horizon: int = 5, n_splits: int = 5,
    min_train: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Compare mean forecast with disagreement-conditioned forecast confidence."""
    if horizon < 1 or n_splits < 1 or min_train < 50:
        raise ValueError("invalid horizon, folds or minimum training size")
    frame = daily_features(bars)
    columns = ["log_return", "realised_vol_20", "range_pct",
               "amihud_proxy", "volume_surprise", "liquidity_volatility"]
    frame["target"] = forward_return(frame["close"], horizon)
    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        fit = train.dropna(subset=["target"])
        valid = test.dropna(subset=["target"])
        if len(fit) < min_train or valid.empty:
            continue
        models = [
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          Ridge(alpha=10.0)),
            make_pipeline(SimpleImputer(strategy="median"),
                          HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=5,
                                                        l2_regularization=2.0,
                                                        random_state=fold)),
        ]
        fold_predictions = []
        for model in models:
            model.fit(fit[columns], fit["target"])
            fold_predictions.append(model.predict(valid[columns]))
        matrix = np.vstack(fold_predictions)
        mean_prediction = matrix.mean(axis=0)
        disagreement = matrix.std(axis=0, ddof=0)
        # Standardise disagreement using training-only ensemble residual dispersion.
        train_forecasts = []
        for model in models:
            train_forecasts.append(model.predict(fit[columns]))
        train_disagreement = np.std(np.vstack(train_forecasts), axis=0)
        scale = float(np.nanmedian(train_disagreement))
        scale = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
        for ts, mean, spread, actual in zip(valid.index, mean_prediction,
                                             disagreement / scale, valid["target"]):
            rows.append({"timestamp": ts, "fold": fold, "prediction": float(mean),
                         "disagreement": float(spread), "target": float(actual),
                         "confidence_weight": float(1.0 / (1.0 + spread))})
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    predictions["weighted_prediction"] = (
        predictions["prediction"] * predictions["confidence_weight"])
    metrics = {}
    for name, values in (("ensemble_mean", predictions["prediction"]),
                         ("confidence_weighted", predictions["weighted_prediction"])):
        ic = spearmanr(values, predictions["target"]).statistic
        metrics[name] = float(ic) if np.isfinite(ic) else np.nan
    disagreement_ic = spearmanr(predictions["disagreement"],
                                predictions["target"].abs()).statistic
    return predictions, {"status": "completed", "observations": n,
                          "results": metrics,
                          "disagreement_abs_return_ic": float(disagreement_ic)
                          if np.isfinite(disagreement_ic) else np.nan,
                          "note": "Only two heterogeneous models; disagreement is a fragile uncertainty proxy, not calibrated epistemic uncertainty."}

"""H06: Daily liquidity-proxy volatility and forward risk."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.features import daily_features


def run_liquidity_volatility_experiment(
    bars: pd.DataFrame, horizon: int = 5, n_splits: int = 5,
    min_train: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Test whether instability in daily Amihud proxy forecasts future volatility."""
    if horizon < 1 or n_splits < 1 or min_train < 40:
        raise ValueError("invalid horizon, folds or minimum training size")
    frame = daily_features(bars)
    returns = np.log(frame["close"]).diff()
    frame["target"] = returns.shift(-1).rolling(horizon, min_periods=horizon).std().shift(-(horizon - 1))
    frame["target"] = returns.shift(-horizon).rolling(horizon, min_periods=horizon).std()
    frame["target"] = frame["target"].shift(-(horizon - 1))
    baseline = ["realised_vol_20", "range_pct", "volume_surprise"]
    augmented = baseline + ["liquidity_volatility", "amihud_proxy"]
    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for family, columns in (("baseline", baseline), ("liquidity_volatility", augmented)):
            fit = train.dropna(subset=["target"])
            valid = test.dropna(subset=["target"])
            if len(fit) < min_train or valid.empty:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler(), Ridge(alpha=10.0))
            model.fit(fit[columns], fit["target"])
            pred = model.predict(valid[columns])
            rows.extend({"timestamp": ts, "fold": fold, "family": family,
                         "prediction": float(p), "target": float(y)}
                        for ts, p, y in zip(valid.index, pred, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    report = []
    for family, group in predictions.groupby("family"):
        ic = spearmanr(group["prediction"], group["target"]).statistic
        report.append({"family": family, "observations": len(group),
                       "spearman_ic": float(ic) if np.isfinite(ic) else np.nan,
                       "rmse": float(np.sqrt(np.mean((group["prediction"] - group["target"]) ** 2)))})
    return predictions, {"status": "completed", "observations": n, "results": report,
                         "target": f"forward {horizon}-day realised volatility",
                         "limitation": "Amihud and range are daily proxies, not quoted spread or order-book depth."}

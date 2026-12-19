"""Strict leave-one-asset-out transfer evaluation for daily OHLCV panels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.features import daily_features, forward_return

_FEATURES = (
    "log_return",
    "realised_vol_20",
    "range_pct",
    "amihud_proxy",
    "volume_surprise",
    "liquidity_volatility",
)


def _score(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(prediction) & np.isfinite(target)
    prediction, target = prediction[valid], target[valid]
    if len(target) < 3:
        return {"observations": len(target), "spearman_ic": np.nan, "mae": np.nan}
    ic = (
        spearmanr(prediction, target).statistic
        if np.ptp(prediction) > 0 and np.ptp(target) > 0
        else np.nan
    )
    return {
        "observations": len(target),
        "spearman_ic": float(ic) if np.isfinite(ic) else np.nan,
        "mae": float(np.mean(np.abs(prediction - target))),
    }


def run_leave_one_asset_out_transfer(
    asset_bars: dict[str, pd.DataFrame],
    *,
    horizon: int = 5,
    n_splits: int = 4,
    min_train: int = 80,
    min_test: int = 10,
    ridge_alpha: float = 10.0,
) -> tuple[pd.DataFrame, dict]:
    """Train on other assets only and evaluate each asset as a fully held-out target.

    For each held-out asset, expanding time folds are defined on that asset's
    dates. Training observations from every *other* asset are admitted only
    when their forward label has fully matured before the held-out test starts.
    No observations or labels from the held-out asset enter fitting, scaling,
    imputation, baseline construction, or domain-shift calibration.

    Domain shift is the RMS robust z-distance of held-out test features from
    the source-training median, scaled by the source-training IQR. This is a
    diagnostic, not a learned acceptance threshold or a guarantee of transfer.
    The source-mean baseline is fitted on exactly the same source rows.
    """
    if not isinstance(asset_bars, dict) or len(asset_bars) < 2:
        raise ValueError("asset_bars must contain at least two assets")
    if any(not isinstance(name, str) or not name.strip() for name in asset_bars):
        raise ValueError("asset names must be non-empty strings")
    if horizon < 1 or n_splits < 1 or min_train < 40 or min_test < 3:
        raise ValueError("invalid horizon, fold count or sample thresholds")
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("ridge_alpha must be finite and positive")

    frames: dict[str, pd.DataFrame] = {}
    for asset, bars in asset_bars.items():
        frame = daily_features(bars)
        frame["date"] = pd.to_datetime(frame["date"], utc=True)
        frame["target"] = forward_return(frame["close"], horizon)
        frame["label_end_date"] = frame["date"].shift(-horizon)
        frames[asset] = frame.set_index("date", drop=False).sort_index()

    records: list[dict] = []
    fold_reports: list[dict] = []
    for held_out_asset, held_out in frames.items():
        n_dates = len(held_out)
        test_size = max(min_test, n_dates // (n_splits + 2))
        if n_dates - n_splits * test_size <= min_train + horizon:
            fold_reports.append({
                "asset": held_out_asset,
                "status": "insufficient_data",
                "observations": n_dates,
            })
            continue

        completed_folds = 0
        for fold, (train_idx, test_idx) in enumerate(
            purged_walk_forward_splits(
                n_dates, n_splits=n_splits, test_size=test_size, embargo=horizon
            ),
            start=1,
        ):
            test_dates = held_out.index[test_idx]
            if len(test_dates) == 0:
                continue
            test_start = test_dates.min()
            test = held_out.loc[test_dates].dropna(subset=["target"])
            test = test.loc[np.isfinite(test[list(_FEATURES)]).any(axis=1)]
            if len(test) < min_test:
                continue

            source_parts = []
            source_assets = []
            for source_asset, source in frames.items():
                if source_asset == held_out_asset:
                    continue
                eligible = source.loc[source["label_end_date"] < test_start]
                eligible = eligible.dropna(subset=["target"])
                if not eligible.empty:
                    source_parts.append(eligible)
                    source_assets.append(source_asset)
            if not source_parts:
                continue
            training = pd.concat(source_parts, axis=0).sort_index()
            training = training.replace([np.inf, -np.inf], np.nan)
            training = training.dropna(subset=["target"])
            if len(training) < min_train:
                continue
            if held_out_asset in source_assets:
                raise RuntimeError("held-out asset leaked into source training set")

            x_train = training[list(_FEATURES)]
            y_train = training["target"].to_numpy(dtype=float)
            x_test = test[list(_FEATURES)]
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=ridge_alpha),
            )
            model.fit(x_train, y_train)
            transferred = model.predict(x_test)
            source_mean = float(np.mean(y_train))
            baseline = np.full(len(test), source_mean, dtype=float)

            # Robust scaling is estimated solely from source-training features.
            medians = x_train.median()
            q25 = x_train.quantile(0.25)
            q75 = x_train.quantile(0.75)
            iqr = (q75 - q25).replace(0, np.nan)
            robust_z = (x_test - medians) / iqr
            finite_z = robust_z.to_numpy(dtype=float)
            domain_shift = (
                float(np.sqrt(np.nanmean(np.square(finite_z))))
                if np.isfinite(finite_z).any() else np.nan
            )

            for timestamp, pred, base_pred, target in zip(
                test.index, transferred, baseline, test["target"].to_numpy(dtype=float)
            ):
                records.append({
                    "timestamp": timestamp,
                    "asset": held_out_asset,
                    "fold": fold,
                    "family": "pooled_transfer",
                    "prediction": float(pred),
                    "baseline_prediction": float(base_pred),
                    "target": float(target),
                    "domain_shift_rms": domain_shift,
                    "source_assets": tuple(sorted(source_assets)),
                    "source_observations": len(training),
                    "source_max_label_end": training["label_end_date"].max(),
                    "test_start": test_start,
                })
            completed_folds += 1
            fold_reports.append({
                "asset": held_out_asset,
                "fold": fold,
                "status": "completed",
                "source_assets": sorted(source_assets),
                "source_observations": int(len(training)),
                "test_observations": len(test),
                "source_max_label_end": training["label_end_date"].max(),
                "test_start": test_start,
                "domain_shift_rms": domain_shift,
                "transfer": _score(transferred, test["target"].to_numpy(dtype=float)),
                "source_mean_baseline": _score(baseline, test["target"].to_numpy(dtype=float)),
            })
        if completed_folds == 0:
            fold_reports.append({
                "asset": held_out_asset,
                "status": "insufficient_source_or_test_data",
                "observations": n_dates,
            })

    predictions = pd.DataFrame(records)
    return predictions, {
        "status": "completed" if not predictions.empty else "insufficient_data",
        "protocol": "strict_leave_one_asset_out",
        "horizon_bars": horizon,
        "held_out_assets": sorted(asset_bars),
        "feature_columns": list(_FEATURES),
        "fold_reports": fold_reports,
        "predictions": len(predictions),
        "scientific_boundary": (
            "Daily OHLCV proxies do not identify order-book mechanics. "
            "Domain shift is descriptive; no automatic fallback threshold is learned."
        ),
    }

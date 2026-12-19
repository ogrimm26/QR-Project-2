"""H12: Cross-asset transfer conditioned on daily OHLCV fingerprint similarity."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import (paired_oos_comparisons, purged_walk_forward_splits,
                                    summarize_oos_predictions)
from alphaforge.features import daily_features, forward_return


def run_microstructure_transfer_experiment(
    asset_bars: dict[str, pd.DataFrame], target_asset: str,
    horizon: int = 5, n_splits: int = 4, min_train: int = 80,
    nearest_k: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Compare target-only and pooled source-asset training.

    Assets must have aligned daily date rows. Source data is restricted to
    timestamps no later than each target fold's training cutoff.
    """
    if target_asset not in asset_bars or len(asset_bars) < 2:
        raise ValueError("provide at least two assets including target_asset")
    if horizon < 1 or n_splits < 1 or min_train < 40 or nearest_k < 1:
        raise ValueError("invalid horizon, folds or minimum training size")
    features = ["log_return", "realised_vol_20", "range_pct",
                "amihud_proxy", "volume_surprise", "liquidity_volatility"]
    frames = {}
    for symbol, bars in asset_bars.items():
        frame = daily_features(bars)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["target"] = forward_return(frame["close"], horizon)
        frame["label_end_date"] = frame["date"].shift(-horizon)
        frame["asset"] = symbol
        frames[symbol] = frame.set_index("date", drop=False)
    target = frames[target_asset].sort_index()
    n = len(target)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}
    rows = []
    source_cutoffs = []
    donor_selection = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train_dates = target.index[train_idx]
        test_dates = target.index[test_idx]
        target_train = target.loc[train_dates].dropna(subset=["target"])
        target_test = target.loc[test_dates].dropna(subset=["target"])
        if len(target_train) < min_train or target_test.empty:
            continue
        # Similarity uses only the target's training period and each source's
        # overlapping training period; no test-period statistics enter it.
        target_fingerprint = target_train[features].median()
        source_frames = []
        for symbol, source in frames.items():
            if symbol == target_asset:
                continue
            source_train = source.loc[source.index.intersection(train_dates)].dropna(subset=["target", "label_end_date"])
            # The source label must be fully realised before the first target test date.
            source_train = source_train[source_train["label_end_date"] < test_dates.min()]
            if len(source_train) < min_train:
                continue
            fingerprint = source_train[features].median()
            scale = target_train[features].std().replace(0, np.nan)
            scaled_distance = ((fingerprint - target_fingerprint) / scale).replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            distance = (
                float(np.sqrt(np.square(scaled_distance).mean()))
                if not scaled_distance.empty else float("inf")
            )
            source_frames.append((distance, source_train))
            source_cutoffs.append({
                "fold": fold,
                "source_asset": symbol,
                "max_source_label_end": source_train["label_end_date"].max(),
                "test_start": test_dates.min(),
            })
        nearest_sources = sorted(
            (item for item in source_frames if np.isfinite(item[0])),
            key=lambda item: item[0],
        )[:nearest_k]
        donor_selection.append({
            "fold": fold,
            "nearest_sources": [item[1]["asset"].iloc[0] for item in nearest_sources],
            "distances": [float(item[0]) for item in nearest_sources],
        })
        for family in ("target_only", "pooled_transfer", "nearest_transfer"):
            fit = target_train.copy()
            selected_sources = (source_frames if family == "pooled_transfer"
                                else nearest_sources if family == "nearest_transfer"
                                else [])
            if selected_sources:
                fit = pd.concat([fit] + [item[1] for item in selected_sources]).sort_index()
            model = make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler(), Ridge(alpha=10.0))
            model.fit(fit[features], fit["target"])
            valid = target_test.dropna(subset=features)
            if valid.empty:
                continue
            pred = model.predict(valid[features])
            rows.extend({"timestamp": ts, "fold": fold, "family": family,
                         "prediction": float(p), "target": float(y)}
                        for ts, p, y in zip(valid.index, pred, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    results = summarize_oos_predictions(
        predictions, horizon=horizon, n_bootstrap=300,
        n_permutations=499, random_state=19,
    )
    paired = paired_oos_comparisons(
        predictions, baseline="target_only", horizon=horizon,
        n_bootstrap=300, random_state=19,
    )
    return predictions, {
        "status": "completed",
        "target_asset": target_asset,
        "results": results,
        "paired_comparisons_vs_target_only": paired,
        "source_training_cutoffs": source_cutoffs,
        "donor_selection_by_fold": donor_selection,
        "nearest_k": nearest_k,
        "label_horizon": horizon,
        "limitation": "Similarity uses trailing daily OHLCV fingerprints, not learned order-book representations.",
    }

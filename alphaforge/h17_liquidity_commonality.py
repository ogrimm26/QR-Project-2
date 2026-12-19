"""H17: Cross-asset commonality in daily liquidity stress."""
from __future__ import annotations
import numpy as np
import pandas as pd
from alphaforge.evaluation import paired_oos_comparisons, purged_walk_forward_splits, summarize_oos_predictions
from alphaforge.features import daily_features
from alphaforge.experiments import _new_model


def build_liquidity_commonality_panel(asset_bars, *, rolling_window=60, min_periods=20, min_assets=3):
    """Build common liquidity stress from trailing-standardised daily Amihud proxies."""
    if len(asset_bars) < min_assets:
        raise ValueError(f"at least {min_assets} assets are required")
    if rolling_window < 10 or not 5 <= min_periods <= rolling_window:
        raise ValueError("invalid rolling-window settings")
    z_scores = {}
    for symbol, bars in asset_bars.items():
        frame = daily_features(bars)
        frame["date"] = pd.to_datetime(frame["date"])
        log_illiq = np.log(frame["amihud_proxy"].clip(lower=1e-12))
        rolling = log_illiq.rolling(rolling_window, min_periods=min_periods)
        scale = rolling.std().where(rolling.std() > 1e-10)
        z_scores[str(symbol)] = ((log_illiq - rolling.mean()) /
            scale).set_axis(pd.DatetimeIndex(frame["date"]))
    panel = pd.DataFrame(z_scores).sort_index()
    count = panel.notna().sum(axis=1)
    common = panel.median(axis=1).where(count >= min_assets)
    result = pd.DataFrame(index=panel.index)
    result["common_liquidity_stress"] = common
    result["liquidity_stress_breadth"] = ((panel > 1.0).sum(axis=1) /
        count.replace(0, np.nan)).where(count >= min_assets)
    result["cross_asset_liquidity_dispersion"] = panel.std(axis=1, ddof=1).where(count >= min_assets)
    result["assets_observed"] = count
    return result


def run_liquidity_commonality_experiment(asset_bars, target_asset, *, horizon=5,
        n_splits=5, min_train=100, rolling_window=60, min_assets=2):
    """Test whether common liquidity stress improves target-asset risk forecasts."""
    if target_asset not in asset_bars:
        raise ValueError("target_asset must be present in asset_bars")
    if horizon < 1 or n_splits < 1 or min_train < 40:
        raise ValueError("invalid horizon, folds or minimum training size")
    peer_assets = {name: bars for name, bars in asset_bars.items()
                   if name != target_asset}
    if len(peer_assets) < min_assets:
        raise ValueError("min_assets must be met by non-target peer assets")
    panel = build_liquidity_commonality_panel(
        peer_assets, rolling_window=rolling_window, min_assets=min_assets
    )
    target = daily_features(asset_bars[target_asset])
    target["date"] = pd.to_datetime(target["date"])
    target = target.set_index("date").sort_index()
    returns = np.log(target["close"]).diff()
    if horizon == 1:
        target["target"] = returns.shift(-1).abs()
    else:
        target["target"] = returns.shift(-1).rolling(horizon,
            min_periods=horizon).std(ddof=0).shift(-(horizon - 1))
    frame = target.join(panel, how="inner").dropna(subset=["common_liquidity_stress"])
    baseline = ["realised_vol_20", "range_pct", "volume_surprise", "amihud_proxy"]
    augmented = baseline + ["common_liquidity_stress", "liquidity_stress_breadth",
                            "cross_asset_liquidity_dispersion"]
    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for family, columns in (("baseline", baseline), ("commonality", augmented)):
            fit = train.dropna(subset=["target"])
            valid = test.dropna(subset=["target"])
            if len(fit) < min_train or valid.empty:
                continue
            model = _new_model("ridge")
            model.fit(fit[columns], fit["target"])
            pred = model.predict(valid[columns])
            rows.extend({"timestamp": ts, "fold": fold, "family": family,
                         "prediction": float(p), "target": float(y)}
                        for ts, p, y in zip(valid.index, pred, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    results = summarize_oos_predictions(predictions, horizon=horizon,
        n_bootstrap=300, n_permutations=499, random_state=19,
        directional_metric=False)
    paired = paired_oos_comparisons(predictions, baseline="baseline", horizon=horizon,
        n_bootstrap=300, random_state=19)
    return predictions, {"status": "completed", "target_asset": target_asset,
        "horizon_days": horizon, "assets": sorted(asset_bars),
        "peer_assets": sorted(peer_assets), "target_excluded_from_common_factor": True,
        "results": results,
        "paired_comparisons_vs_baseline": paired,
        "limitation": "Daily Amihud commonality proxy; no direct quote or depth observations."}

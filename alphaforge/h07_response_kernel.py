"""H07: Lagged response-kernel term structure of signed-flow innovations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.experiments import _new_model, aggregate_trade_bars
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.falsification import benjamini_hochberg, circular_shift_test


def build_response_kernel_features(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    kernel_lags: int = 6,
    estimation_window: int = 120,
    min_periods: int = 40,
) -> pd.DataFrame:
    """Estimate a rolling lagged flow-to-return response profile.

    At timestamp t, kernel coefficient k is estimated from pairs
    (flow_innovation[s], return[s+k]) whose return is observed no later than t.
    The feature therefore uses no future return relative to its timestamp.
    Bars are event-time bars from aggregate_trade_bars: empty clock intervals
    are not inserted.
    """
    if kernel_lags < 2 or estimation_window < 20 or min_periods < 10:
        raise ValueError("kernel_lags >= 2, estimation_window >= 20 and min_periods >= 10 required")
    if min_periods > estimation_window:
        raise ValueError("min_periods cannot exceed estimation_window")
    bars = aggregate_trade_bars(trades, bar_seconds)
    flow = bars["ofi"].astype(float)
    flow_mean = flow.rolling(estimation_window, min_periods=min_periods).mean()
    flow_innovation = flow - flow_mean
    returns = bars["return_1"].astype(float)
    bars["flow_innovation"] = flow_innovation

    kernel_columns = []
    for lag in range(kernel_lags):
        lagged_flow = flow_innovation.shift(lag)
        covariance = lagged_flow.rolling(
            estimation_window, min_periods=min_periods
        ).cov(returns)
        variance = lagged_flow.rolling(
            estimation_window, min_periods=min_periods
        ).var()
        name = f"kernel_lag_{lag}"
        bars[name] = covariance / (variance + 1e-10)
        kernel_columns.append(name)

    kernel = bars[kernel_columns]
    bars["kernel_energy"] = np.sqrt((kernel ** 2).sum(axis=1, min_count=kernel_lags))
    bars["kernel_signed_area"] = kernel.sum(axis=1, min_count=kernel_lags)
    bars["kernel_peak_lag"] = kernel.abs().to_numpy().argmax(axis=1).astype(float)
    bars.loc[kernel.isna().any(axis=1), "kernel_peak_lag"] = np.nan
    bars["kernel_early_late_ratio"] = (
        kernel.iloc[:, :max(1, kernel_lags // 2)].abs().mean(axis=1) /
        (kernel.iloc[:, max(1, kernel_lags // 2):].abs().mean(axis=1) + 1e-10)
    )
    bars["kernel_reversal"] = (
        kernel.iloc[:, :max(1, kernel_lags // 2)].mean(axis=1) *
        kernel.iloc[:, max(1, kernel_lags // 2):].mean(axis=1)
    )
    bars["momentum_5"] = returns.rolling(5, min_periods=5).sum()
    bars["momentum_20"] = returns.rolling(20, min_periods=10).sum()
    bars["volatility_20"] = returns.rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_response_kernel_experiment(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    horizon: int = 1,
    n_splits: int = 5,
    min_train_bars: int = 60,
    kernel_lags: int = 6,
    estimation_window: int = 120,
) -> tuple[pd.DataFrame, dict]:
    """Compare baseline, current flow, and response-kernel shape OOS."""
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("horizon, n_splits and min_train_bars must be positive")
    bars = build_response_kernel_features(
        trades, bar_seconds, kernel_lags, estimation_window,
        min_periods=min(40, estimation_window))
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    kernel_columns = [f"kernel_lag_{lag}" for lag in range(kernel_lags)]
    families = {
        "baseline": ["momentum_5", "momentum_20", "volatility_20"],
        "current_flow": ["flow_innovation", "momentum_5", "momentum_20",
                         "volatility_20"],
        "response_kernel": kernel_columns + [
            "kernel_energy", "kernel_signed_area", "kernel_peak_lag",
            "kernel_early_late_ratio", "kernel_reversal",
            "momentum_5", "momentum_20", "volatility_20",
        ],
    }
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    folds = purged_walk_forward_splits(
        n, n_splits=n_splits, test_size=test_size, embargo=horizon)
    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx].dropna(subset=["target"])
        test = bars.iloc[test_idx].dropna(subset=["target"])
        if len(train) < min_train_bars or test.empty:
            continue
        for family, columns in families.items():
            fit_frame = train.dropna(subset=columns)
            valid = test.dropna(subset=columns)
            if len(fit_frame) < min_train_bars or valid.empty:
                continue
            model = _new_model("ridge")
            model.fit(fit_frame[columns], fit_frame["target"])
            predicted = model.predict(valid[columns])
            rows.extend({
                "timestamp": ts, "fold": fold_id, "family": family,
                "prediction": float(pred), "target": float(actual),
            } for ts, pred, actual in zip(valid.index, predicted, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}
    summary = []
    for family, group in predictions.groupby("family"):
        group = group.sort_values("timestamp")
        null = circular_shift_test(
            group["prediction"], group["target"],
            n_permutations=499, min_shift=max(5, 2 * horizon))
        summary.append({
            "family": family, "observations": len(group),
            "spearman_ic": null["ic"], "shift_test_p": null["p_value"],
            "directional_accuracy": float(
                (np.sign(group["prediction"]) == np.sign(group["target"])).mean()),
        })
    q_values = benjamini_hochberg([item["shift_test_p"] for item in summary])
    for item, q_value in zip(summary, q_values):
        item["bh_q_value"] = float(q_value) if np.isfinite(q_value) else np.nan
    return predictions, {
        "status": "completed", "bars": n,
        "results": sorted(summary, key=lambda item: item["spearman_ic"]
                          if np.isfinite(item["spearman_ic"]) else -np.inf,
                          reverse=True),
    }

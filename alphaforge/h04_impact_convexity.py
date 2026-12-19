"""H04: Nonlinear price-impact response to signed order flow."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.experiments import _new_model, aggregate_trade_bars
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.falsification import benjamini_hochberg, circular_shift_test


def _rolling_quadratic_impact(ofi: pd.Series, returns: pd.Series,
                              window: int, min_periods: int) -> pd.Series:
    """Trailing OLS coefficient on |OFI|² in |return| ~ |OFI| + |OFI|²."""
    x = ofi.abs().to_numpy(dtype=float)
    y = returns.abs().to_numpy(dtype=float)
    result = np.full(len(x), np.nan)
    for end in range(min_periods - 1, len(x)):
        start = max(0, end - window + 1)
        xx, yy = x[start:end + 1], y[start:end + 1]
        valid = np.isfinite(xx) & np.isfinite(yy)
        if valid.sum() < min_periods:
            continue
        design = np.column_stack([np.ones(valid.sum()), xx[valid], xx[valid] ** 2])
        try:
            result[end] = np.linalg.lstsq(design, yy[valid], rcond=None)[0][2]
        except np.linalg.LinAlgError:
            continue
    return pd.Series(result, index=ofi.index)


def build_impact_features(trades: pd.DataFrame, bar_seconds: int = 60,
                          impact_window: int = 30) -> pd.DataFrame:
    """Build causal linear and quadratic impact features from trade bars."""
    if impact_window < 8:
        raise ValueError("impact_window must be at least 8")
    bars = aggregate_trade_bars(trades, bar_seconds)
    bars["ofi_abs"] = bars["ofi"].abs()
    bars["signed_ofi_squared"] = bars["ofi"] * bars["ofi"].abs()
    bars["impact_curvature"] = _rolling_quadratic_impact(
        bars["ofi"], bars["return_1"], impact_window,
        min_periods=max(8, impact_window // 2))
    bars["signed_impact_curvature"] = (
        np.sign(bars["ofi"]) * bars["impact_curvature"] * bars["ofi_abs"] ** 2
    )
    bars["impact_sensitivity"] = (
        bars["return_1"].abs() / (bars["ofi_abs"] + 1e-8)
    ).rolling(impact_window, min_periods=max(8, impact_window // 2)).median()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_impact_convexity_experiment(
    trades: pd.DataFrame, bar_seconds: int = 60, horizon: int = 1,
    n_splits: int = 5, min_train_bars: int = 50,
    impact_window: int = 30,
) -> tuple[pd.DataFrame, dict]:
    """Compare baseline, linear-flow and nonlinear-impact models OOS."""
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("horizon, n_splits and min_train_bars must be positive")
    bars = build_impact_features(trades, bar_seconds, impact_window)
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    families = {
        "baseline": ["momentum_5", "momentum_20", "volatility_20"],
        "linear_flow": ["ofi", "momentum_5", "momentum_20", "volatility_20"],
        "nonlinear_impact": ["ofi", "signed_ofi_squared", "impact_curvature",
                             "signed_impact_curvature", "impact_sensitivity",
                             "momentum_5", "momentum_20", "volatility_20"],
    }
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    folds = purged_walk_forward_splits(n, n_splits=n_splits,
                                       test_size=test_size, embargo=horizon)
    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx].dropna(subset=["target"])
        test = bars.iloc[test_idx].dropna(subset=["target"])
        if len(train) < min_train_bars or test.empty:
            continue
        for family, columns in families.items():
            model = _new_model("ridge")
            model.fit(train[columns], train["target"])
            predictions = model.predict(test[columns])
            rows.extend({"timestamp": ts, "fold": fold_id, "family": family,
                         "prediction": float(pred), "target": float(actual)}
                        for ts, pred, actual in zip(test.index, predictions, test["target"]))
    output = pd.DataFrame(rows)
    if output.empty:
        return output, {"status": "insufficient_data", "bars": n}
    report = []
    for family, group in output.groupby("family"):
        group = group.sort_values("timestamp")
        null = circular_shift_test(group["prediction"], group["target"],
                                   n_permutations=499, min_shift=max(5, 2 * horizon))
        report.append({
            "family": family, "observations": len(group),
            "spearman_ic": null["ic"], "shift_test_p": null["p_value"],
            "directional_accuracy": float(
                (np.sign(group["prediction"]) == np.sign(group["target"])).mean()
            ),
        })
    q_values = benjamini_hochberg([item["shift_test_p"] for item in report])
    for item, q_value in zip(report, q_values):
        item["bh_q_value"] = float(q_value) if np.isfinite(q_value) else np.nan
    return output, {"status": "completed", "bars": n,
                    "results": sorted(report, key=lambda x: x["spearman_ic"]
                                      if np.isfinite(x["spearman_ic"]) else -np.inf,
                                      reverse=True)}

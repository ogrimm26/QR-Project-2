"""H01: Trade-derived proxy for asymmetric recovery after flow shocks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from alphaforge.experiments import aggregate_trade_bars
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.falsification import circular_shift_test, benjamini_hochberg
from alphaforge.experiments import _new_model


def build_recovery_asymmetry_features(
    trades: pd.DataFrame, bar_seconds: int = 60,
    shock_window: int = 60, recovery_window: int = 20,
) -> pd.DataFrame:
    """Track price recovery from the latest trailing extreme-flow shock.

    This is explicitly a trade-price proxy, not measured quote depth recovery.
    """
    if shock_window < 10 or recovery_window < 2:
        raise ValueError("shock_window must be >= 10 and recovery_window >= 2")
    bars = aggregate_trade_bars(trades, bar_seconds)
    flow_mean = bars["ofi"].rolling(shock_window, min_periods=10).mean()
    flow_std = bars["ofi"].rolling(shock_window, min_periods=10).std()
    bars["flow_shock_z"] = (bars["ofi"] - flow_mean) / (flow_std + 1e-10)
    shock = bars["flow_shock_z"].abs() >= 2.0
    last_shock = np.full(len(bars), -1, dtype=int)
    last_sign = np.zeros(len(bars))
    latest = -1
    sign = 0.0
    for i, is_shock in enumerate(shock.fillna(False).to_numpy()):
        if is_shock:
            latest, sign = i, float(np.sign(bars["flow_shock_z"].iloc[i]))
        last_shock[i], last_sign[i] = latest, sign
    age = np.where(last_shock >= 0, np.arange(len(bars)) - last_shock, np.nan)
    shock_price = np.where(last_shock >= 0,
                           bars["close"].to_numpy()[np.maximum(last_shock, 0)], np.nan)
    signed_move = np.log(bars["close"].to_numpy() / shock_price)
    bars["shock_age"] = age
    bars["recovery_progress"] = -last_sign * signed_move
    bars["downside_recovery"] = bars["recovery_progress"].where(last_sign < 0)
    bars["upside_recovery"] = bars["recovery_progress"].where(last_sign > 0)
    bars["recovery_asymmetry"] = (
        bars["downside_recovery"].rolling(recovery_window, min_periods=3).mean()
        - bars["upside_recovery"].rolling(recovery_window, min_periods=3).mean()
    )
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_recovery_asymmetry_experiment(
    trades: pd.DataFrame, bar_seconds: int = 60, horizon: int = 1,
    n_splits: int = 5, min_train_bars: int = 60,
    shock_window: int = 60, recovery_window: int = 20,
) -> tuple[pd.DataFrame, dict]:
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("invalid experiment parameters")
    bars = build_recovery_asymmetry_features(
        trades, bar_seconds, shock_window, recovery_window)
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    families = {
        "baseline": ["momentum_5", "volatility_20"],
        "recovery_asymmetry": ["momentum_5", "volatility_20",
                               "recovery_progress", "recovery_asymmetry",
                               "shock_age"],
    }
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1):
        train, test = bars.iloc[train_idx], bars.iloc[test_idx]
        for family, cols in families.items():
            fit = train.dropna(subset=["target"])
            valid = test.dropna(subset=["target"])
            if len(fit) < min_train_bars or valid.empty:
                continue
            model = _new_model("ridge")
            model.fit(fit[cols], fit["target"])
            pred = model.predict(valid[cols])
            rows.extend({"timestamp": ts, "fold": fold, "family": family,
                         "prediction": float(p), "target": float(y)}
                        for ts, p, y in zip(valid.index, pred, valid["target"]))
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}
    summaries = []
    for family, group in predictions.groupby("family"):
        null = circular_shift_test(group["prediction"], group["target"],
                                   n_permutations=499, min_shift=max(5, 2*horizon))
        summaries.append({"family": family, "observations": len(group),
                          "spearman_ic": null["ic"], "shift_test_p": null["p_value"]})
    q = benjamini_hochberg([x["shift_test_p"] for x in summaries])
    for item, value in zip(summaries, q):
        item["bh_q_value"] = float(value) if np.isfinite(value) else np.nan
    return predictions, {"status": "completed", "bars": n, "results": summaries,
                         "limitation": "Trade-price recovery proxy; not order-book liquidity recovery."}

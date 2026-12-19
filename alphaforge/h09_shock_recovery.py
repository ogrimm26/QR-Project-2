"""H09: Causal shock-recovery half-life proxy."""
from __future__ import annotations
import numpy as np
import pandas as pd
from alphaforge.experiments import aggregate_trade_bars, _new_model
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.falsification import circular_shift_test, benjamini_hochberg


def build_recovery_half_life_features(
    trades: pd.DataFrame, bar_seconds: int = 60,
    shock_window: int = 60, max_recovery_bars: int = 30,
) -> pd.DataFrame:
    """Estimate observed age-to-half-recovery from the latest flow shock."""
    if shock_window < 10 or max_recovery_bars < 2:
        raise ValueError("invalid shock or recovery window")
    bars = aggregate_trade_bars(trades, bar_seconds)
    mean = bars["ofi"].rolling(shock_window, min_periods=10).mean()
    std = bars["ofi"].rolling(shock_window, min_periods=10).std()
    z = (bars["ofi"] - mean) / (std + 1e-10)
    prices = bars["close"].to_numpy()
    shock_indices, shock_signs = [], []
    half_lives = np.full(len(bars), np.nan)
    progress = np.full(len(bars), np.nan)
    shock_age = np.full(len(bars), np.nan)
    for i in range(len(bars)):
        if np.isfinite(z.iloc[i]) and abs(z.iloc[i]) >= 2:
            shock_indices.append(i)
            shock_signs.append(float(np.sign(z.iloc[i])))
        if not shock_indices:
            continue
        j, sign = shock_indices[-1], shock_signs[-1]
        age = i - j
        if age > max_recovery_bars:
            continue
        displacement = sign * np.log(prices[i] / prices[j])
        progress[i] = max(0.0, 1.0 - displacement / (abs(np.log(prices[j] / prices[max(j-1, 0)])) + 1e-8))
        shock_age[i] = age
        # First observed crossing of half the initial price displacement.
        initial = abs(np.log(prices[j] / prices[max(j-1, 0)]))
        if initial > 1e-10 and displacement <= 0.5 * initial:
            half_lives[i] = age
    bars["recovery_progress"] = progress
    bars["shock_age"] = shock_age
    bars["recovery_half_life"] = pd.Series(half_lives, index=bars.index).groupby(
        pd.Series(shock_indices if len(shock_indices) == len(bars) else
                  np.zeros(len(bars)), index=bars.index)).transform("min")
    # A stable rolling summary of observed ages; unresolved shocks remain censored.
    bars["half_life_proxy"] = bars["recovery_half_life"].rolling(
        max_recovery_bars, min_periods=2).median()
    bars["shock_zscore"] = z
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_shock_recovery_experiment(
    trades: pd.DataFrame, bar_seconds: int = 60, horizon: int = 1,
    n_splits: int = 5, min_train_bars: int = 60,
) -> tuple[pd.DataFrame, dict]:
    bars = build_recovery_half_life_features(trades, bar_seconds)
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    families = {"baseline": ["momentum_5", "volatility_20"],
                "recovery": ["momentum_5", "volatility_20",
                             "recovery_progress", "shock_age", "shock_zscore"]}
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1):
        train, test = bars.iloc[train_idx], bars.iloc[test_idx]
        for family, cols in families.items():
            fit, valid = train.dropna(subset=["target"]), test.dropna(subset=["target"])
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
        null = circular_shift_test(group.prediction, group.target,
                                   n_permutations=499, min_shift=max(5, 2*horizon))
        summaries.append({"family": family, "observations": len(group),
                          "spearman_ic": null["ic"], "shift_test_p": null["p_value"]})
    q = benjamini_hochberg([x["shift_test_p"] for x in summaries])
    for item, value in zip(summaries, q):
        item["bh_q_value"] = float(value) if np.isfinite(value) else np.nan
    return predictions, {"status": "completed", "bars": n, "results": summaries,
                         "limitation": "Recovery is inferred from trade-price displacement and aggressor-flow shocks; not order-book depth recovery."}

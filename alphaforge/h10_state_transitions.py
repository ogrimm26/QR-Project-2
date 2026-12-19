"""H10: Online market-state transitions and conditional alpha."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.experiments import _new_model, aggregate_trade_bars
from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.falsification import benjamini_hochberg, circular_shift_test


def build_state_transition_features(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    state_window: int = 60,
    transition_window: int = 60,
    min_periods: int = 20,
) -> pd.DataFrame:
    """Construct causal three-factor market states and transition surprise.

    State bits encode whether trailing volatility, absolute OFI and sign entropy
    exceed their own trailing means. The rolling statistics include the current
    bar but never future bars. State IDs are compact 3-bit integers.
    """
    if state_window < 10 or transition_window < 10 or min_periods < 5:
        raise ValueError("windows must be >= 10 and min_periods >= 5")
    if min_periods > state_window:
        raise ValueError("min_periods cannot exceed state_window")
    bars = aggregate_trade_bars(trades, bar_seconds)
    state_inputs = {
        "volatility": bars["volatility_20"],
        "flow_magnitude": bars["ofi"].abs(),
        "sign_entropy": bars["sign_entropy"],
    }
    state_bits = []
    for name, values in state_inputs.items():
        rolling_mean = values.rolling(
            state_window, min_periods=min_periods
        ).mean()
        rolling_std = values.rolling(
            state_window, min_periods=min_periods
        ).std()
        z_name = f"state_z_{name}"
        bars[z_name] = (values - rolling_mean) / (rolling_std + 1e-10)
        state_bits.append((bars[z_name] > 0).where(bars[z_name].notna()).astype(float))

    bit_frame = pd.concat(state_bits, axis=1)
    valid_state = bit_frame.notna().all(axis=1)
    state = sum(bit_frame.iloc[:, i].fillna(0).astype(int) * (1 << i)
                for i in range(3)).astype(float)
    bars["market_state"] = state.where(valid_state)
    previous_state = bars["market_state"].shift(1)
    bars["state_transition"] = (
        bars["market_state"].ne(previous_state) & valid_state & previous_state.notna()
    ).astype(float)
    bit_changes = sum(
        bit_frame.iloc[:, i].ne(bit_frame.iloc[:, i].shift(1)).astype(float)
        for i in range(3)
    )
    bars["state_transition_distance"] = bit_changes.where(valid_state & previous_state.notna())
    state_segment = bars["state_transition"].eq(1).cumsum().where(valid_state)
    bars["state_age"] = state_segment.groupby(state_segment).cumcount() + 1
    transition_rate = bars["state_transition"].shift(1).rolling(
        transition_window, min_periods=min_periods
    ).mean()
    bars["state_surprise"] = (
        bars["state_transition_distance"] *
        -np.log(transition_rate.clip(lower=1e-4, upper=1.0))
    )
    bars["state_volatility"] = bars["state_z_volatility"]
    bars["state_flow"] = bars["state_z_flow_magnitude"]
    bars["state_entropy"] = bars["state_z_sign_entropy"]
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["momentum_20"] = bars["return_1"].rolling(20, min_periods=10).sum()
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)


def run_state_transition_experiment(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    horizon: int = 1,
    n_splits: int = 5,
    min_train_bars: int = 60,
    state_window: int = 60,
    transition_window: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """Test whether transition features add OOS information beyond state levels."""
    if horizon < 1 or n_splits < 1 or min_train_bars < 1:
        raise ValueError("horizon, n_splits and min_train_bars must be positive")
    bars = build_state_transition_features(
        trades, bar_seconds, state_window, transition_window,
        min_periods=min(20, state_window))
    bars["target"] = np.log(bars["close"].shift(-horizon) / bars["close"])
    baseline = ["momentum_5", "momentum_20", "volatility_20"]
    state_levels = baseline + [
        "state_volatility", "state_flow", "state_entropy", "market_state",
    ]
    transition_features = state_levels + [
        "state_transition", "state_transition_distance",
        "state_age", "state_surprise",
    ]
    families = {
        "baseline": baseline,
        "state_levels": state_levels,
        "state_transitions": transition_features,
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
    summaries = []
    for family, group in predictions.groupby("family"):
        group = group.sort_values("timestamp")
        null = circular_shift_test(
            group["prediction"], group["target"],
            n_permutations=499, min_shift=max(5, 2 * horizon))
        summaries.append({
            "family": family, "observations": len(group),
            "spearman_ic": null["ic"], "shift_test_p": null["p_value"],
            "directional_accuracy": float(
                (np.sign(group["prediction"]) == np.sign(group["target"])).mean()),
        })
    q_values = benjamini_hochberg([item["shift_test_p"] for item in summaries])
    for item, q_value in zip(summaries, q_values):
        item["bh_q_value"] = float(q_value) if np.isfinite(q_value) else np.nan
    return predictions, {
        "status": "completed", "bars": n,
        "results": sorted(summaries, key=lambda item: item["spearman_ic"]
                          if np.isfinite(item["spearman_ic"]) else -np.inf,
                          reverse=True),
    }

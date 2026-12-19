"""H15: Mechanism-diverse conditional ensemble baseline."""
from __future__ import annotations
import numpy as np
import pandas as pd

from alphaforge.evaluation import (paired_oos_comparisons, purged_walk_forward_splits,\n                                    summarize_oos_predictions)
from alphaforge.features import daily_features, forward_return
from alphaforge.experiments import _new_model


def run_mechanism_ensemble_experiment(
    bars: pd.DataFrame, horizon: int = 5, n_splits: int = 5,
    min_train: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Combine distinct price, range/liquidity and volume mechanisms OOS."""
    if horizon < 1 or n_splits < 1 or min_train < 50:
        raise ValueError("invalid horizon, folds or minimum training size")
    frame = daily_features(bars)
    frame["target"] = forward_return(frame["close"], horizon)
    mechanisms = {
        "trend": ["log_return", "volume_surprise"],
        "range_risk": ["range_pct", "realised_vol_20"],
        "liquidity": ["amihud_proxy", "liquidity_volatility"],
    }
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
        forecasts = {}
        for mechanism, columns in mechanisms.items():
            model = _new_model("ridge")
            model.fit(fit[columns], fit["target"])
            forecasts[mechanism] = model.predict(valid[columns])
        matrix = np.column_stack(list(forecasts.values()))
        # Equal-weight ensemble deliberately avoids validation-set weight fitting.
        ensemble = matrix.mean(axis=1)
        disagreement = matrix.std(axis=1)
        for i, (ts, actual) in enumerate(zip(valid.index, valid["target"])):
            row = {"timestamp": ts, "fold": fold, "target": float(actual),
                   "ensemble_prediction": float(ensemble[i]),
                   "mechanism_disagreement": float(disagreement[i])}
            row.update({f"pred_{name}": float(values[i])
                        for name, values in forecasts.items()})
            rows.append(row)
    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "observations": n}
    long_predictions = []
    for family, column in (
        ("trend", "pred_trend"),
        ("range_risk", "pred_range_risk"),
        ("liquidity", "pred_liquidity"),
        ("equal_weight_ensemble", "ensemble_prediction"),
    ):
        long_predictions.append(
            predictions[["timestamp", "fold", "target", column]]
            .rename(columns={column: "prediction"})
            .assign(family=family)
        )
    long_frame = pd.concat(long_predictions, ignore_index=True)
    results = summarize_oos_predictions(
        long_frame, horizon=horizon, n_bootstrap=300,
        n_permutations=499, random_state=19,
    )
    paired = paired_oos_comparisons(
        long_frame, baseline="trend", horizon=horizon,
        n_bootstrap=300, random_state=19,
    )
    return predictions, {
        "status": "completed",
        "observations": n,
        "results": results,
        "paired_comparisons_vs_trend": paired,
        "diversity_diagnostic": float(predictions["mechanism_disagreement"].mean()),
        "warning": "Mechanism labels are feature-group proxies; independence is not established.",
    }

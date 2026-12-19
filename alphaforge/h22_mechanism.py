"""Nested H22 ablations for buy/sell asymmetry and state interactions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.evaluation import (
    paired_oos_comparisons,
    purged_walk_forward_splits,
    summarize_oos_predictions,
)
from alphaforge.experiments import _new_model
from alphaforge.h21_flow_regime import (
    build_flow_regime_features,
    forward_return_target,
)


def run_h22_mechanism_ablation(
    trades: pd.DataFrame,
    *,
    bar_seconds: int = 60,
    horizon: int = 10,
    execution_delay: int = 1,
    n_splits: int = 5,
    min_train_bars: int = 80,
    state_window: int = 120,
    min_periods: int = 40,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
) -> tuple[pd.DataFrame, dict]:
    """Isolate the incremental value of H22 buy/sell and state interactions.

    The ablation compares symmetric buy/sell flow, volatility interactions,
    tail interactions, and the full H22 specification on identical OOS
    timestamps. Coefficients are standardized Ridge coefficients recorded
    per fold; their sign stability is descriptive, not inferential.
    """
    if horizon < 1 or execution_delay < 0 or n_splits < 1:
        raise ValueError(
            "horizon and n_splits must be positive; execution_delay must be non-negative"
        )
    if min_train_bars < 20:
        raise ValueError("min_train_bars must be at least 20")
    if n_bootstrap < 100 or n_permutations < 1:
        raise ValueError("invalid bootstrap or permutation count")

    bars = build_flow_regime_features(
        trades,
        bar_seconds=bar_seconds,
        state_window=state_window,
        min_periods=min_periods,
    )
    bars["target"] = forward_return_target(
        bars["close"], horizon=horizon, execution_delay=execution_delay
    )

    baseline = ["momentum_5", "momentum_20", "volatility_20"]
    families = {
        "baseline": baseline,
        "linear_flow": baseline + ["ofi"],
        "H22_symmetric_buy_sell": baseline + ["buy_flow", "sell_flow"],
        "H22_volatility_interactions": baseline + [
            "buy_flow", "sell_flow", "buy_flow_high_vol", "sell_flow_high_vol",
        ],
        "H22_tail_interactions": baseline + [
            "buy_flow", "sell_flow", "buy_flow_tail", "sell_flow_tail",
        ],
        "H22_full": baseline + [
            "buy_flow", "sell_flow", "buy_flow_high_vol", "sell_flow_high_vol",
            "buy_flow_tail", "sell_flow_tail",
        ],
    }

    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n}

    folds = purged_walk_forward_splits(
        n, n_splits=n_splits, test_size=test_size, embargo=horizon
    )
    prediction_rows: list[dict] = []
    coefficient_rows: list[dict] = []

    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx].dropna(subset=["target"])
        test = bars.iloc[test_idx].dropna(subset=["target"])
        if len(train) < min_train_bars or test.empty:
            continue

        for family, columns in families.items():
            model = _new_model("ridge")
            model.fit(train[columns], train["target"])
            predicted = model.predict(test[columns])
            prediction_rows.extend({
                "timestamp": timestamp,
                "fold": fold_id,
                "family": family,
                "prediction": float(prediction),
                "target": float(actual),
            } for timestamp, prediction, actual in zip(
                test.index, predicted, test["target"]
            ))

            if family.startswith("H22_"):
                imputer = model[0]
                keep = ~np.isnan(imputer.statistics_)
                retained_features = np.asarray(columns)[keep]
                coefficients = np.asarray(model[-1].coef_, dtype=float)
                for feature, coefficient in zip(retained_features, coefficients):
                    coefficient_rows.append({
                        "family": family,
                        "fold": fold_id,
                        "feature": str(feature),
                        "standardized_coefficient": float(coefficient),
                    })

    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}

    summaries = summarize_oos_predictions(
        predictions,
        horizon=horizon,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        random_state=37,
    )
    paired_baseline = paired_oos_comparisons(
        predictions,
        baseline="baseline",
        horizon=horizon,
        n_bootstrap=n_bootstrap,
        random_state=37,
    )
    paired_linear = paired_oos_comparisons(
        predictions,
        baseline="linear_flow",
        horizon=horizon,
        n_bootstrap=n_bootstrap,
        random_state=41,
    )

    coefficient_frame = pd.DataFrame(coefficient_rows)
    if coefficient_frame.empty:
        coefficient_stability = []
    else:
        coefficient_stability = []
        grouped = coefficient_frame.groupby(["family", "feature"], sort=True)
        for (family, feature), group in grouped:
            values = group["standardized_coefficient"].to_numpy(dtype=float)
            coefficient_stability.append({
                "family": family,
                "feature": feature,
                "fold_count": int(len(values)),
                "mean_coefficient": float(np.mean(values)),
                "coefficient_std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "positive_fold_fraction": float(np.mean(values > 0)),
                "negative_fold_fraction": float(np.mean(values < 0)),
            })

    return predictions, {
        "status": "completed",
        "bars": int(n),
        "horizon_bars": int(horizon),
        "execution_delay_bars": int(execution_delay),
        "families": {name: columns for name, columns in families.items()},
        "results": summaries,
        "paired_comparisons_vs_baseline": paired_baseline,
        "paired_comparisons_vs_linear_flow": paired_linear,
        "fold_coefficients": coefficient_rows,
        "coefficient_stability": coefficient_stability,
        "interpretation_boundary": (
            "Standardized Ridge coefficients and fold sign fractions are "
            "descriptive diagnostics. They are not causal effects, structural "
            "impact estimates, or independent statistical tests."
        ),
    }

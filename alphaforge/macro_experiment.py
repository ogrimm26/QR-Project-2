"""Walk-forward tests of macro features against a market-only baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.falsification import benjamini_hochberg
from alphaforge.evaluation import (
    paired_oos_comparisons,
    purged_walk_forward_splits,
    summarize_oos_predictions,
)


def _paired_mae_test(group: pd.DataFrame, *, horizon: int) -> dict:
    """HAC test of paired absolute-error improvement, positive when macro wins."""
    wide_prediction = group.pivot(
        index="timestamp", columns="family", values="prediction"
    ).sort_index()
    wide_target = group.pivot(
        index="timestamp", columns="family", values="target"
    ).sort_index()
    if not {"market_only", "macro_augmented"}.issubset(wide_prediction.columns):
        return {"observations": 0, "mae_improvement": np.nan,
                "hac_t": np.nan, "p_value": np.nan,
                "ci_lower": np.nan, "ci_upper": np.nan}
    target = wide_target["market_only"]
    same_target = np.isclose(
        target, wide_target["macro_augmented"], rtol=1e-10, atol=1e-12
    )
    baseline_error = (target - wide_prediction["market_only"]).abs().where(same_target)
    macro_error = (target - wide_prediction["macro_augmented"]).abs().where(same_target)
    paired = pd.concat([baseline_error, macro_error], axis=1).dropna()
    paired.columns = ["baseline_error", "macro_error"]
    differential = (
        paired["baseline_error"] - paired["macro_error"]
    ).to_numpy(dtype=float)
    n = len(differential)
    if n < 20:
        return {"observations": n, "mae_improvement": float(np.mean(differential)) if n else np.nan,
                "hac_t": np.nan, "p_value": np.nan,
                "ci_lower": np.nan, "ci_upper": np.nan}
    centered = differential - differential.mean()
    max_lag = min(max(5, horizon - 1), n - 1)
    long_run_variance = float(np.dot(centered, centered) / n)
    for lag in range(1, max_lag + 1):
        autocovariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run_variance += 2.0 * weight * autocovariance
    standard_error = np.sqrt(max(long_run_variance, 0.0) / n)
    if standard_error == 0:
        statistic = np.nan
        p_value = np.nan
        lower = upper = float(differential.mean())
    else:
        statistic = float(differential.mean() / standard_error)
        p_value = float(2.0 * student_t.sf(abs(statistic), df=n - 1))
        critical = float(student_t.ppf(0.975, df=n - 1))
        lower = float(differential.mean() - critical * standard_error)
        upper = float(differential.mean() + critical * standard_error)
    return {
        "observations": n,
        "mae_improvement": float(differential.mean()),
        "hac_t": statistic, "p_value": p_value,
        "ci_lower": lower, "ci_upper": upper,
        "hac_lags": max_lag,
    }


def run_macro_financial_experiment(
    panel: pd.DataFrame,
    *,
    horizon: int = 1,
    n_splits: int = 5,
    min_train: int = 100,
    alpha: float = 10.0,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 19,
) -> tuple[pd.DataFrame, dict]:
    """Compare macro-augmented Ridge with market-only Ridge on identical OOS dates.

    The input must be built by build_macro_market_panel. Features are lagged
    market returns/volatility and point-in-time macro columns; forward labels
    are never used as predictors. Each fold fits imputation, scaling and Ridge
    exclusively on that fold's training segment.
    """
    required = {"decision_date", "close", "target_forward_log_return"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"panel missing columns: {sorted(missing)}")
    if horizon < 1 or n_splits < 1 or min_train < 20 or alpha <= 0:
        raise ValueError("invalid horizon, fold count, minimum training size or alpha")
    frame = panel.copy().sort_values("decision_date", kind="mergesort").reset_index(drop=True)
    frame["decision_date"] = pd.to_datetime(frame["decision_date"], utc=True, errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["target_forward_log_return"] = pd.to_numeric(
        frame["target_forward_log_return"], errors="coerce"
    )
    if frame["decision_date"].isna().any() or frame["decision_date"].duplicated().any():
        raise ValueError("decision_date must be valid and unique")
    if not np.isfinite(frame["close"].dropna()).all() or (frame["close"].dropna() <= 0).any():
        raise ValueError("close prices must be finite and positive")
    returns = np.log(frame["close"]).diff()
    frame["market_return_lag1"] = returns.shift(1)
    frame["market_return_lag5"] = returns.shift(1).rolling(5, min_periods=5).sum()
    frame["market_volatility_20"] = returns.shift(1).rolling(20, min_periods=20).std()
    baseline_features = [
        "market_return_lag1", "market_return_lag5", "market_volatility_20"
    ]
    macro_features = [
        column for column in frame.columns
        if column.endswith(("__level", "__change", "__pct_change", "__yoy_pct_change", "_spread"))
    ]
    macro_features = [
        column for column in macro_features
        if frame[column].notna().any() and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not macro_features:
        raise ValueError("panel contains no usable point-in-time macro features")
    usable = frame.dropna(
        subset=["target_forward_log_return", *baseline_features]
    ).reset_index(drop=True)
    if len(usable) < min_train + n_splits * 10:
        return pd.DataFrame(), {
            "status": "insufficient_data", "observations": len(usable),
            "macro_features": macro_features,
        }
    x_base = usable[baseline_features].to_numpy(dtype=float)
    x_macro = usable[macro_features].to_numpy(dtype=float)
    y = usable["target_forward_log_return"].to_numpy(dtype=float)
    timestamps = usable["decision_date"].to_numpy()
    prediction_rows = []
    folds_used = 0
    threshold_history = {}
    test_size = max(10, len(usable) // (n_splits + 2))
    for fold, (train_idx, test_idx) in enumerate(purged_walk_forward_splits(
        len(usable), n_splits=n_splits, test_size=test_size, embargo=horizon
    )):
        if len(train_idx) < min_train:
            continue
        if not np.isfinite(y[train_idx]).all() or not np.isfinite(y[test_idx]).all():
            continue
        volatility_cut = float(np.median(x_base[train_idx, 2]))
        regimes = np.where(
            x_base[test_idx, 2] >= volatility_cut, "high_volatility", "low_volatility"
        )
        regime_axes = {"volatility": regimes}
        macro_regime_specs = {
            "policy": ("FEDFUNDS__change", "absolute_upper_quartile",
                       "policy_shift", "policy_stable"),
            "inflation": ("CPIAUCSL__yoy_pct_change", "upper_median",
                          "inflation_acceleration", "lower_inflation_momentum"),
            "credit": ("BAA10Y_AAA10Y_spread", "upper_median",
                       "credit_stress", "lower_credit_stress"),
        }
        fold_thresholds = {
            "volatility": {
                "feature": "market_volatility_20", "rule": "training_median",
                "threshold": volatility_cut,
                "high_state": "high_volatility", "low_state": "low_volatility",
            }
        }
        for axis, (feature, rule, high_label, low_label) in macro_regime_specs.items():
            if feature not in usable.columns:
                continue
            train_values = pd.to_numeric(
                usable.iloc[train_idx][feature], errors="coerce"
            ).to_numpy(dtype=float)
            test_values = pd.to_numeric(
                usable.iloc[test_idx][feature], errors="coerce"
            ).to_numpy(dtype=float)
            finite_train = train_values[np.isfinite(train_values)]
            if not len(finite_train):
                continue
            if rule == "absolute_upper_quartile":
                threshold = float(np.quantile(np.abs(finite_train), 0.75))
                high_mask = np.abs(test_values) > threshold
            else:
                threshold = float(np.median(finite_train))
                high_mask = test_values > threshold
            labels = np.where(high_mask, high_label, low_label).astype(object)
            labels[~np.isfinite(test_values)] = "unclassified"
            regime_axes[axis] = labels
            fold_thresholds[axis] = {
                "feature": feature, "rule": rule, "threshold": threshold,
                "high_state": high_label, "low_state": low_label,
            }
        models = {
            "market_only": (x_base, make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha)
            )),
            "macro_augmented": (np.column_stack([x_base, x_macro]), make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(), Ridge(alpha=alpha)
            )),
        }
        for family, (features, model) in models.items():
            model.fit(features[train_idx], y[train_idx])
            predicted = model.predict(features[test_idx])
            for offset, (index, value) in enumerate(zip(test_idx, predicted)):
                row = {
                    "timestamp": timestamps[index], "fold": fold,
                    "family": family, "prediction": float(value),
                    "target": float(y[index]),
                }
                for axis, labels in regime_axes.items():
                    row[f"{axis}_regime"] = str(labels[offset])
                prediction_rows.append(row)
        folds_used += 1
        threshold_history[str(fold)] = fold_thresholds
    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "folds": 0}
    results = summarize_oos_predictions(
        predictions, group_columns=("family",), horizon=horizon,
        n_bootstrap=n_bootstrap, n_permutations=n_permutations,
        random_state=random_state, directional_metric=True,
    )
    regime_results = []
    regime_comparisons = []
    axes = sorted(
        column.removesuffix("_regime")
        for column in predictions.columns if column.endswith("_regime")
    )
    for axis in axes:
        column = f"{axis}_regime"
        axis_results = summarize_oos_predictions(
            predictions, group_columns=("family", column), horizon=horizon,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations,
            random_state=random_state, directional_metric=True,
        )
        regime_results.extend({"regime_axis": axis, **item} for item in axis_results)
        for state, group in predictions.groupby(column, sort=True):
            for comparison in paired_oos_comparisons(
                group, baseline="market_only", horizon=horizon,
                n_bootstrap=n_bootstrap, random_state=random_state,
            ):
                regime_comparisons.append({
                    "regime_axis": axis, "regime": state, **comparison
                })
    conditional_q = benjamini_hochberg(
        [item["shift_test_p"] for item in regime_results]
    )
    for item, q_value in zip(regime_results, conditional_q):
        item["bh_q_value_global_regimes"] = (
            float(q_value) if np.isfinite(q_value) else np.nan
        )
    conditional_loss = []
    for axis in axes:
        column = f"{axis}_regime"
        for state, group in predictions.groupby(column, sort=True):
            loss_result = _paired_mae_test(group, horizon=horizon)
            conditional_loss.append({
                "regime_axis": axis, "regime": state, **loss_result
            })
    loss_q = benjamini_hochberg([item["p_value"] for item in conditional_loss])
    for item, q_value in zip(conditional_loss, loss_q):
        item["bh_q_value_global_loss_tests"] = (
            float(q_value) if np.isfinite(q_value) else np.nan
        )
    paired = paired_oos_comparisons(
        predictions, baseline="market_only", horizon=horizon,
        n_bootstrap=n_bootstrap, random_state=random_state,
    )
    return predictions, {
        "status": "completed", "folds": folds_used,
        "observations": int(predictions["timestamp"].nunique()),
        "macro_features": macro_features,
        "market_features": baseline_features,
        "results": results, "paired_comparisons": paired,
        "regime_results": regime_results,
        "regime_comparisons": regime_comparisons,
        "regime_thresholds": threshold_history,
        "conditional_loss_tests": conditional_loss,
        "target": "forward_log_return",
        "decision_time": "market close; macro vintage strictly before decision date",
        "horizon": horizon, "fold_embargo": horizon, "ridge_alpha": alpha,
    }

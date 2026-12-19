"""First empirical engine: trade-sign entropy and conditional order flow."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.evaluation import summarize_oos_predictions, paired_oos_comparisons

def aggregate_trade_bars(trades: pd.DataFrame, bar_seconds: int = 60) -> pd.DataFrame:
    """Aggregate timestamped trades into causal fixed-width bars."""
    required = {"timestamp", "price", "size", "side"}
    missing = required.difference(trades.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if bar_seconds < 1:
        raise ValueError("bar_seconds must be positive")
    frame = trades.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame["size"] = pd.to_numeric(frame["size"], errors="coerce")
    frame["side"] = pd.to_numeric(frame["side"], errors="coerce")
    if frame.empty:
        raise ValueError("No trades supplied")
    if frame["timestamp"].isna().any():
        raise ValueError("timestamp contains missing or invalid values")
    numeric = frame[["price", "size", "side"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("price, size and side must be finite numeric values")
    # Stable ordering preserves the input sequence when exchange timestamps tie.
    frame = frame.sort_values("timestamp", kind="mergesort")
    if (frame["price"] <= 0).any() or (frame["size"] < 0).any():
        raise ValueError("Invalid price or size")
    if not frame["side"].isin([-1, 1]).all():
        raise ValueError("side must be +1 (buyer-initiated) or -1 (seller-initiated)")
    frame["bar"] = frame["timestamp"].dt.floor(f"{bar_seconds}s")
    frame["signed_size"] = frame["size"] * frame["side"]
    frame["buy_size"] = frame["size"].where(frame["side"] > 0, 0.0)
    frame["sell_size"] = frame["size"].where(frame["side"] < 0, 0.0)
    frame["buy_count"] = (frame["side"] > 0).astype(int)
    frame["sell_count"] = (frame["side"] < 0).astype(int)
    grouped = frame.groupby("bar", sort=True)
    bars = grouped.agg(
        close=("price", "last"), volume=("size", "sum"),
        signed_volume=("signed_size", "sum"), buy_volume=("buy_size", "sum"),
        sell_volume=("sell_size", "sum"), buy_count=("buy_count", "sum"),
        sell_count=("sell_count", "sum"), trade_count=("side", "size"),
    )
    bars["return_1"] = np.log(bars["close"]).diff()
    total_count = bars["buy_count"] + bars["sell_count"]
    p_buy = bars["buy_count"] / total_count.replace(0, np.nan)
    p_sell = 1 - p_buy
    entropy_terms = -(p_buy * np.log(p_buy.clip(lower=1e-12)) +
                     p_sell * np.log(p_sell.clip(lower=1e-12)))
    bars["sign_entropy"] = entropy_terms.fillna(0.0)
    bars["ofi"] = bars["signed_volume"] / bars["volume"].replace(0, np.nan)
    bars["entropy_mean_20"] = bars["sign_entropy"].rolling(20, min_periods=10).mean()
    bars["entropy_innovation"] = bars["sign_entropy"] - bars["entropy_mean_20"]
    bars["ofi_mean_5"] = bars["ofi"].rolling(5, min_periods=3).mean()
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["momentum_20"] = bars["return_1"].rolling(20, min_periods=20).sum()
    bars["ofi_entropy"] = bars["ofi"] * bars["sign_entropy"]
    bars["ofi_entropy_innovation"] = bars["ofi"] * bars["entropy_innovation"]
    bars["volatility_20"] = bars["return_1"].rolling(20, min_periods=10).std()
    return bars.replace([np.inf, -np.inf], np.nan)

def _new_model(name: str):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             Ridge(alpha=10.0))
    if name == "hist_gradient_boosting":
        return make_pipeline(SimpleImputer(strategy="median"),
                             HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=7,
                                                            l2_regularization=2.0,
                                                            random_state=17))
    raise ValueError(f"Unknown model: {name}")

def run_entropy_experiment(trades: pd.DataFrame, bar_seconds: int = 60,
                           horizon: int = 1, n_splits: int = 5,
                           min_train_bars: int = 50,
                           execution_delay: int = 1) -> tuple[pd.DataFrame, dict]:
    """Compare price/flow baselines with entropy augmentation out of sample.

    Each fold fits preprocessing and model parameters on past observations only.
    Target is the forward close-to-close log return after the configured
    execution delay. Prediction is formed at bar close; the economic evaluator
    holds each forecast for the matching horizon using overlapping cohorts.
    """
    if horizon < 1 or n_splits < 1 or min_train_bars < 1 or execution_delay < 0:
        raise ValueError(
            "horizon, n_splits and min_train_bars must be positive; "
            "execution_delay must be non-negative"
        )
    bars = aggregate_trade_bars(trades, bar_seconds)
    entry = bars["close"].shift(-execution_delay)
    exit_price = bars["close"].shift(-(execution_delay + horizon))
    bars["target"] = np.log(exit_price / entry)
    feature_sets = {
        "momentum": ["momentum_5", "momentum_20", "volatility_20"],
        "flow": ["ofi", "ofi_mean_5", "momentum_5", "volatility_20"],
        "entropy": ["sign_entropy", "entropy_innovation", "volatility_20"],
        "interaction": ["ofi", "sign_entropy", "entropy_innovation",
                        "ofi_entropy", "ofi_entropy_innovation",
                        "momentum_5", "momentum_20", "volatility_20"],
    }
    outputs = []
    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    first_test = n - n_splits * test_size
    if first_test <= min_train_bars + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "bars": n,
                                "minimum_training_bars": min_train_bars,
                                "required_initial_history": min_train_bars + horizon + 1}
    folds = list(purged_walk_forward_splits(n, n_splits=n_splits,
                                            test_size=test_size, embargo=horizon))
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx]
        test = bars.iloc[test_idx]
        if len(train) < min_train_bars:
            continue
        for family, columns in feature_sets.items():
            for model_name in ("ridge", "hist_gradient_boosting"):
                fit_frame = train.dropna(subset=["target"])
                if len(fit_frame) < min_train_bars:
                    continue
                model = _new_model(model_name)
                model.fit(fit_frame[columns], fit_frame["target"])
                # Retain every test timestamp, including rows whose forward
                # label is not yet observable (for example, the final H bars).
                # Inference routines use the NaN target mask without compressing
                # the original time axis, preserving gaps for block resampling.
                pred = model.predict(test[columns])
                for timestamp, prediction, actual in zip(
                    test.index, pred, test["target"]
                ):
                    outputs.append({
                        "timestamp": timestamp,
                        "fold": fold_id,
                        "family": family,
                        "model": model_name,
                        "prediction": float(prediction),
                        "target": float(actual) if np.isfinite(actual) else np.nan,
                    })
    predictions = pd.DataFrame(outputs)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n,
                              "minimum_training_bars": min_train_bars}
    summary = summarize_oos_predictions(
        predictions, group_columns=("family", "model"), horizon=horizon,
        n_bootstrap=300, n_permutations=499, random_state=19,
    )
    paired_vs_momentum = []
    paired_vs_flow = []
    for model_name in predictions["model"].unique():
        model_frame = predictions.loc[predictions["model"] == model_name]
        paired_vs_momentum.extend(paired_oos_comparisons(
            model_frame, baseline="momentum", horizon=horizon,
            n_bootstrap=300, random_state=19,
        ))
        paired_vs_flow.extend(paired_oos_comparisons(
            model_frame, baseline="flow", horizon=horizon,
            n_bootstrap=300, random_state=23,
        ))
    return predictions, {"status": "completed", "bars": n,
                          "bar_seconds": bar_seconds, "horizon_bars": horizon,
                          "execution_delay_bars": execution_delay,
                          "n_splits": n_splits, "min_train_bars": min_train_bars,
                          "fold_embargo_bars": horizon,
                          "target": (
                              f"log(close[t+{execution_delay + horizon}]/"
                              f"close[t+{execution_delay}])"
                          ),
                          "decision_time": "bar_close",
                          "random_seeds": {"hist_gradient_boosting": 17,
                                           "circular_shift": 19,
                                           "block_bootstrap": 19},
                          "feature_families": list(feature_sets),
                          "paired_comparisons_vs_momentum": paired_vs_momentum,
                          "paired_comparisons_vs_flow": paired_vs_flow,
                          "results": sorted(summary, key=lambda x: x["spearman_ic"]
                                            if np.isfinite(x["spearman_ic"]) else -np.inf,
                                            reverse=True)}

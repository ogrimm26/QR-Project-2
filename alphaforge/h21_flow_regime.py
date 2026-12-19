"""H21-H23: Tail-conditioned flow information and regime-dependent transmission.

All state variables are built from timestamped trades. They are trade-flow
proxies: without quotes or order messages they do not identify queue depth,
passive liquidity, or participant intent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.evaluation import (
    paired_oos_comparisons,
    purged_walk_forward_splits,
    summarize_oos_predictions,
)
from alphaforge.experiments import _new_model, aggregate_trade_bars


def build_flow_regime_features(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    state_window: int = 120,
    min_periods: int = 40,
) -> pd.DataFrame:
    """Build causal flow-tail, volatility-state, and signed-flow lag features.

    Tail thresholds and tail-kurtosis estimates are shifted by one bar, so the
    current bar is excluded from its own reference distribution. Volatility
    thresholds are also based only on prior observations. Features are
    available at the close of their indexed event-time bar.
    """
    if state_window < 20 or min_periods < 10:
        raise ValueError("state_window must be >= 20 and min_periods >= 10")
    if min_periods > state_window:
        raise ValueError("min_periods cannot exceed state_window")

    bars = aggregate_trade_bars(trades, bar_seconds)
    flow = bars["ofi"].astype(float)
    flow_abs = flow.abs()
    prior_flow_abs = flow_abs.shift(1)
    tail_threshold = prior_flow_abs.rolling(
        state_window, min_periods=min_periods
    ).quantile(0.90)

    bars["flow_abs"] = flow_abs
    bars["flow_tail_threshold"] = tail_threshold
    bars["flow_extremeness"] = flow_abs / tail_threshold.replace(0.0, np.nan)
    bars["flow_tail_state"] = (
        flow_abs > tail_threshold
    ).where(tail_threshold.notna() & flow_abs.notna()).astype(float)
    bars["flow_tail_kurtosis"] = prior_flow_abs.rolling(
        state_window, min_periods=min_periods
    ).kurt()

    volatility = bars["return_1"].rolling(20, min_periods=10).std()
    prior_volatility = volatility.shift(1)
    volatility_threshold = prior_volatility.rolling(
        state_window, min_periods=min_periods
    ).median()
    bars["volatility_state_threshold"] = volatility_threshold
    bars["high_volatility_state"] = (
        volatility > volatility_threshold
    ).where(volatility.notna() & volatility_threshold.notna()).astype(float)

    bars["buy_flow"] = flow.clip(lower=0.0)
    bars["sell_flow"] = (-flow).clip(lower=0.0)
    bars["tail_conditioned_flow"] = flow * bars["flow_tail_state"]
    bars["buy_flow_high_vol"] = bars["buy_flow"] * bars["high_volatility_state"]
    bars["sell_flow_high_vol"] = bars["sell_flow"] * bars["high_volatility_state"]
    bars["buy_flow_tail"] = bars["buy_flow"] * bars["flow_tail_state"]
    bars["sell_flow_tail"] = bars["sell_flow"] * bars["flow_tail_state"]

    for lag in (1, 2, 3):
        bars[f"ofi_lag_{lag}"] = flow.shift(lag)
    bars["lagged_flow_sum_3"] = sum(
        bars[f"ofi_lag_{lag}"] for lag in (1, 2, 3)
    )
    bars["tail_lagged_flow"] = (
        bars["lagged_flow_sum_3"] * bars["flow_tail_state"]
    )
    bars["momentum_5"] = bars["return_1"].rolling(5, min_periods=5).sum()
    bars["momentum_20"] = bars["return_1"].rolling(20, min_periods=10).sum()
    bars["volatility_20"] = volatility
    return bars.replace([np.inf, -np.inf], np.nan)


def forward_return_target(
    close: pd.Series,
    horizon: int = 1,
    execution_delay: int = 1,
) -> pd.Series:
    """Return the future close-to-close return earned after execution delay.

    A feature row at bar t is available at that bar's close. With delay d and
    holding horizon h, its label is close[t+d+h] / close[t+d] - 1, matching
    the execution simulator's position shift and subsequent return interval.
    """
    if horizon < 1 or execution_delay < 0:
        raise ValueError("horizon must be positive and execution_delay non-negative")
    entry = close.shift(-execution_delay)
    exit_price = close.shift(-(execution_delay + horizon))
    return np.log(exit_price / entry)


def run_flow_regime_suite(
    trades: pd.DataFrame,
    bar_seconds: int = 60,
    horizon: int = 1,
    n_splits: int = 5,
    min_train_bars: int = 80,
    state_window: int = 120,
    min_periods: int = 40,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    execution_delay: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """Run H21-H23 as matched walk-forward ablations against one baseline.

    H21 tests whether current signed flow adds information when current absolute
    OFI is extreme relative to its prior empirical distribution. H22 separates buy and sell pressure
    and allows their slopes to differ in high-volatility and tail states.
    H23 tests whether lagged signed flow adds information beyond current flow.

    All families use identical expanding folds and forward-return targets.
    Training labels are purged by the forecast horizon.
    """
    if horizon < 1 or n_splits < 1 or min_train_bars < 20:
        raise ValueError("horizon and n_splits must be positive; min_train_bars >= 20")
    if execution_delay < 0:
        raise ValueError("execution_delay must be non-negative")
    if n_bootstrap < 100 or n_permutations < 1:
        raise ValueError("n_bootstrap must be >= 100 and n_permutations must be positive")

    bars = build_flow_regime_features(
        trades, bar_seconds=bar_seconds,
        state_window=state_window, min_periods=min_periods,
    )
    bars["target"] = forward_return_target(
        bars["close"], horizon=horizon, execution_delay=execution_delay
    )
    baseline = ["momentum_5", "momentum_20", "volatility_20"]
    families = {
        "baseline": baseline,
        "linear_flow": baseline + ["ofi"],
        "H21_tail_conditioned_flow": baseline + [
            "ofi", "flow_tail_state", "flow_extremeness",
            "flow_tail_kurtosis", "tail_conditioned_flow",
        ],
        "H22_asymmetric_regime_impact": baseline + [
            "buy_flow", "sell_flow", "buy_flow_high_vol",
            "sell_flow_high_vol", "buy_flow_tail", "sell_flow_tail",
        ],
        "H23_lagged_flow_transmission": baseline + [
            "ofi", "ofi_lag_1", "ofi_lag_2", "ofi_lag_3",
            "lagged_flow_sum_3", "tail_lagged_flow",
        ],
    }

    n = len(bars)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train_bars + horizon:
        return pd.DataFrame(), {
            "status": "insufficient_data", "bars": n,
        }

    folds = purged_walk_forward_splits(
        n, n_splits=n_splits, test_size=test_size, embargo=horizon
    )
    rows: list[dict] = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        train = bars.iloc[train_idx].dropna(subset=["target"])
        test = bars.iloc[test_idx].dropna(subset=["target"])
        if len(train) < min_train_bars or test.empty:
            continue
        for family, columns in families.items():
            # Imputation and scaling are fitted separately inside each fold.
            model = _new_model("ridge")
            model.fit(train[columns], train["target"])
            predicted = model.predict(test[columns])
            rows.extend({
                "timestamp": timestamp,
                "fold": fold_id,
                "family": family,
                "prediction": float(prediction),
                "target": float(actual),
            } for timestamp, prediction, actual in zip(
                test.index, predicted, test["target"]
            ))

    predictions = pd.DataFrame(rows)
    if predictions.empty:
        return predictions, {"status": "insufficient_data", "bars": n}

    summaries = summarize_oos_predictions(
        predictions, horizon=horizon, n_bootstrap=n_bootstrap,
        n_permutations=n_permutations, random_state=23,
    )
    paired = paired_oos_comparisons(
        predictions, baseline="baseline", horizon=horizon,
        n_bootstrap=n_bootstrap, random_state=23,
    )
    paired_linear = paired_oos_comparisons(
        predictions, baseline="linear_flow", horizon=horizon,
        n_bootstrap=n_bootstrap, random_state=29,
    )
    valid_tail = bars["flow_tail_state"].dropna()
    valid_vol = bars["high_volatility_state"].dropna()
    diagnostics = {
        "bars": int(n),
        "tail_state_observations": int(valid_tail.size),
        "tail_state_fraction": float(valid_tail.mean()) if not valid_tail.empty else np.nan,
        "high_volatility_fraction": float(valid_vol.mean()) if not valid_vol.empty else np.nan,
        "flow_extremeness_median": float(bars["flow_extremeness"].median()),
        "flow_extremeness_p95": float(bars["flow_extremeness"].quantile(0.95)),
        "decision_time": "bar close; features use current and past trades only",
        "sampling_unit": "event-time trade bars",
    }
    return predictions, {
        "status": "completed",
        "bars": n,
        "horizon_bars": horizon,
        "execution_delay_bars": execution_delay,
        "results": summaries,
        "paired_comparisons_vs_baseline": paired,
        "paired_comparisons_vs_linear_flow": paired_linear,
        "feature_diagnostics": diagnostics,
        "limitations": [
            "Flow-tail state is a proxy for unusually large executed-flow imbalance, not latent liquidity-demand tails.",
            "Trade data cannot identify displayed depth, queue replenishment, cancellations, or passive market impact.",
            "Event-time bars are not equally spaced in clock time.",
            "OOS forecast diagnostics are not net trading results; execution costs and capacity require separate analysis.",
        ],
    }

"""H11: complexity-regularised symbolic alpha discovery on daily OHLCV."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alphaforge.evaluation import purged_walk_forward_splits
from alphaforge.features import daily_features, forward_return


_BASE = ("log_return", "realised_vol_20", "range_pct",
         "amihud_proxy", "volume_surprise", "liquidity_volatility")


def _expression_library(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, int]]:
    """Small interpretable grammar; every primitive is point-in-time."""
    x = {name: frame[name].replace([np.inf, -np.inf], np.nan) for name in _BASE}
    library = {name: (value, 1) for name, value in x.items()}
    for name, value in x.items():
        library[f"sign_{name}"] = (np.sign(value), 2)
        library[f"rank_{name}"] = (
            value.rolling(60, min_periods=20).rank(pct=True), 3)
        library[f"change_{name}"] = (value.diff(5), 2)
    library["return_x_volume_surprise"] = (
        x["log_return"] * x["volume_surprise"], 3)
    library["return_over_volatility"] = (
        x["log_return"] / (x["realised_vol_20"].abs() + 1e-8), 3)
    library["flow_proxy_x_illiquidity"] = (
        x["volume_surprise"] * x["amihud_proxy"], 3)
    library["range_x_liquidity_vol"] = (
        x["range_pct"] * x["liquidity_volatility"], 3)
    library["volatility_adjusted_range"] = (
        x["range_pct"] / (x["realised_vol_20"].abs() + 1e-8), 3)
    return {name: (value.replace([np.inf, -np.inf], np.nan), complexity)
            for name, (value, complexity) in library.items()}


def _fitness(signal: pd.Series, target: pd.Series, complexity: int,
             min_observations: int, complexity_penalty: float) -> float:
    pair = pd.concat([signal.rename("x"), target.rename("y")], axis=1).dropna()
    if len(pair) < min_observations or pair["x"].nunique() < 3:
        return -np.inf
    ic = spearmanr(pair["x"], pair["y"]).statistic
    if not np.isfinite(ic):
        return -np.inf
    return float(abs(ic) - complexity_penalty * complexity)


def run_symbolic_discovery(
    bars: pd.DataFrame,
    horizon: int = 5,
    n_splits: int = 5,
    min_train: int = 100,
    complexity_penalty: float = 0.002,
) -> tuple[pd.DataFrame, dict]:
    """Select one symbolic expression per training fold and score it OOS.

    The grammar is deliberately finite and interpretable. Selection uses only
    each fold's training segment; the test segment is never used for search.
    """
    if horizon < 1 or n_splits < 1 or min_train < 40 or complexity_penalty < 0:
        raise ValueError("invalid horizon, folds, minimum training size or penalty")
    frame = daily_features(bars)
    frame["target"] = forward_return(frame["close"], horizon)
    library = _expression_library(frame)
    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {"status": "insufficient_data", "observations": n}
    predictions = []
    selections = []
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]
        scores = []
        for name, (signal, complexity) in library.items():
            score = _fitness(signal.iloc[train_idx], train["target"],
                             complexity, min_train, complexity_penalty)
            scores.append((score, name, complexity))
        scores.sort(reverse=True)
        selected = scores[0]
        if not np.isfinite(selected[0]):
            continue
        score, name, complexity = selected
        train_signal = library[name][0].iloc[train_idx]
        test_signal = library[name][0].iloc[test_idx]
        valid_train = pd.concat([train_signal, train["target"]], axis=1).dropna()
        valid_test = pd.concat([test_signal, test["target"]], axis=1).dropna()
        if len(valid_train) < min_train or valid_test.empty:
            continue
        # Fit a scale and orientation on training only; OOS signal is unchanged.
        orientation = np.sign(spearmanr(valid_train.iloc[:, 0],
                                        valid_train.iloc[:, 1]).statistic)
        if not np.isfinite(orientation) or orientation == 0:
            orientation = 1.0
        train_std = valid_train.iloc[:, 0].std()
        if not np.isfinite(train_std) or train_std <= 0:
            continue
        prediction = orientation * valid_test.iloc[:, 0] / train_std
        for timestamp, pred, actual in zip(valid_test.index, prediction,
                                            valid_test.iloc[:, 1]):
            predictions.append({"timestamp": timestamp, "fold": fold,
                                "expression": name, "complexity": complexity,
                                "prediction": float(pred), "target": float(actual)})
        selections.append({"fold": fold, "expression": name,
                           "complexity": complexity, "train_fitness": float(score),
                           "train_observations": len(valid_train),
                           "test_observations": len(valid_test)})
    result = pd.DataFrame(predictions)
    if result.empty:
        return result, {"status": "insufficient_data", "observations": n}
    ic = float(spearmanr(result["prediction"], result["target"]).statistic)
    return result, {"status": "completed", "observations": n,
                    "oos_observations": len(result), "oos_spearman_ic": ic,
                    "selected_expressions": selections,
                    "grammar_size": len(library),
                    "warning": "Finite-grammar discovery prototype; selection bias and data-snooping still require broader nested validation."}

"""H11: complexity-regularised symbolic alpha discovery on daily OHLCV."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphaforge.evaluation import (paired_oos_comparisons, purged_walk_forward_splits,
                                    summarize_oos_predictions)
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
    grammar_version = "h11_finite_ohlcv_v1"
    grammar_manifest = [
        {"expression": name, "complexity": complexity}
        for name, (_signal, complexity) in sorted(library.items())
    ]
    grammar_sha256 = hashlib.sha256(
        json.dumps(
            grammar_manifest, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    predictions = []
    selections = []
    candidate_audit = []
    inner_fold_counts = []
    candidate_fold_attempts = 0
    valid_candidate_fold_scores = 0

    def current_search_budget() -> dict:
        return {
            "grammar_version": grammar_version,
            "grammar_sha256": grammar_sha256,
            "grammar_size": len(library),
            "outer_folds_attempted": len(inner_fold_counts),
            "outer_folds_with_selection": len(selections),
            "inner_fold_counts": list(inner_fold_counts),
            "candidate_proposals": len(library) * len(inner_fold_counts),
            "candidate_fold_attempts": candidate_fold_attempts,
            "valid_candidate_fold_scores": valid_candidate_fold_scores,
            "selection_decisions": len(selections),
            "complexity_penalty": float(complexity_penalty),
            "horizon": int(horizon),
            "outer_splits": int(n_splits),
            "minimum_training_observations": int(min_train),
        }

    n = len(frame)
    test_size = max(20, n // (n_splits + 2))
    if n - n_splits * test_size <= min_train + horizon:
        return pd.DataFrame(), {
            "status": "insufficient_data",
            "observations": n,
            "grammar_version": grammar_version,
            "grammar_size": len(library),
            "grammar_manifest": grammar_manifest,
            "grammar_sha256": grammar_sha256,
            "search_budget": current_search_budget(),
            "candidate_audit": candidate_audit,
        }
    for fold, (train_idx, test_idx) in enumerate(
        purged_walk_forward_splits(n, n_splits, test_size, embargo=horizon), 1
    ):
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]
        inner_test_size = max(20, len(train) // 5)
        inner_folds = list(purged_walk_forward_splits(
            len(train), n_splits=3, test_size=inner_test_size, embargo=horizon
        ))
        inner_fold_counts.append({"fold": int(fold), "count": len(inner_folds)})
        fold_attempts = len(library) * len(inner_folds)
        candidate_fold_attempts += fold_attempts
        if not inner_folds:
            candidate_audit.append({
                "fold": int(fold),
                "candidate_count": len(library),
                "inner_fold_count": 0,
                "candidate_fold_attempts": 0,
                "scored_candidate_count": 0,
                "rejected_candidate_count": len(library),
                "candidate_scores": [],
                "rejected_candidates": [
                    {
                        "expression": name,
                        "complexity": complexity,
                        "reason": "no_inner_validation_folds",
                    }
                    for name, (_signal, complexity) in sorted(library.items())
                ],
            })
            continue
        scores = []
        inner_signs = {}
        fold_candidate_scores = []
        rejected_candidates = []
        for name, (signal, complexity) in library.items():
            fold_ics = []
            for inner_train_idx, inner_valid_idx in inner_folds:
                inner_train = train.iloc[inner_train_idx]
                inner_valid = train.iloc[inner_valid_idx]
                if len(inner_train) < max(30, min_train // 2):
                    continue
                valid_pair = pd.concat([
                    signal.iloc[train_idx].iloc[inner_valid_idx].rename("signal"),
                    inner_valid["target"].rename("target"),
                ], axis=1).dropna()
                if (len(valid_pair) < max(20, min_train // 3)
                        or valid_pair["signal"].nunique() < 3
                        or valid_pair["target"].nunique() < 3):
                    continue
                ic_value = spearmanr(
                    valid_pair["signal"], valid_pair["target"]
                ).statistic
                if np.isfinite(ic_value):
                    fold_ics.append(float(ic_value))
            if not fold_ics:
                rejected_candidates.append({
                    "expression": name,
                    "complexity": int(complexity),
                    "reason": "no_valid_inner_oos_ic",
                })
                continue
            mean_abs_ic = float(np.mean(np.abs(fold_ics)))
            mean_signed_ic = float(np.mean(fold_ics))
            score = mean_abs_ic - complexity_penalty * complexity
            scores.append((score, name, complexity, mean_signed_ic))
            inner_signs[name] = fold_ics
            valid_candidate_fold_scores += len(fold_ics)
            fold_candidate_scores.append({
                "expression": name,
                "complexity": int(complexity),
                "mean_abs_ic": mean_abs_ic,
                "mean_signed_ic": mean_signed_ic,
                "score": float(score),
                "inner_fold_count": len(fold_ics),
            })
        fold_candidate_scores.sort(
            key=lambda item: (-item["score"], item["expression"])
        )
        rejected_candidates.sort(key=lambda item: item["expression"])
        candidate_audit.append({
            "fold": int(fold),
            "candidate_count": len(library),
            "inner_fold_count": len(inner_folds),
            "candidate_fold_attempts": fold_attempts,
            "scored_candidate_count": len(fold_candidate_scores),
            "rejected_candidate_count": len(rejected_candidates),
            "candidate_scores": fold_candidate_scores,
            "rejected_candidates": rejected_candidates,
        })
        scores.sort(key=lambda item: (-item[0], item[1]))
        if not scores or not np.isfinite(scores[0][0]):
            continue
        score, name, complexity, mean_inner_ic = scores[0]
        train_signal = library[name][0].iloc[train_idx]
        test_signal = library[name][0].iloc[test_idx]
        valid_train = pd.concat([train_signal, train["target"]], axis=1).dropna()
        valid_test = pd.concat([test_signal, test["target"]], axis=1).dropna()
        if len(valid_train) < min_train or valid_test.empty:
            continue
        orientation = np.sign(mean_inner_ic)
        if not np.isfinite(orientation) or orientation == 0:
            orientation = 1.0
        train_std = valid_train.iloc[:, 0].std()
        if not np.isfinite(train_std) or train_std <= 0:
            continue
        prediction = orientation * valid_test.iloc[:, 0] / train_std
        baseline_columns = list(_BASE)
        baseline_fit = train.dropna(subset=["target"])
        baseline_valid = test.loc[valid_test.index]
        baseline_model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)
        )
        baseline_model.fit(baseline_fit[baseline_columns], baseline_fit["target"])
        baseline_prediction = baseline_model.predict(baseline_valid[baseline_columns])
        for timestamp, pred, actual, base_pred in zip(
            valid_test.index, prediction, valid_test.iloc[:, 1], baseline_prediction
        ):
            predictions.append({
                "timestamp": timestamp, "fold": fold, "family": "symbolic",
                "expression": name, "complexity": complexity,
                "prediction": float(pred), "target": float(actual),
            })
            predictions.append({
                "timestamp": timestamp, "fold": fold, "family": "baseline",
                "expression": "baseline", "complexity": 0,
                "prediction": float(base_pred), "target": float(actual),
            })
        selections.append({
            "fold": fold, "expression": name, "complexity": complexity,
            "inner_oos_mean_abs_ic": float(score + complexity_penalty * complexity),
            "inner_oos_mean_signed_ic": mean_inner_ic,
            "inner_fold_count": len(inner_signs[name]),
            "train_observations": len(valid_train),
            "test_observations": len(valid_test),
        })
    result = pd.DataFrame(predictions)
    if result.empty:
        return result, {
            "status": "insufficient_data",
            "observations": n,
            "grammar_version": grammar_version,
            "grammar_size": len(library),
            "grammar_manifest": grammar_manifest,
            "grammar_sha256": grammar_sha256,
            "search_budget": current_search_budget(),
            "candidate_audit": candidate_audit,
        }
    results = summarize_oos_predictions(
        result, horizon=horizon, n_bootstrap=300,
        n_permutations=499, random_state=19,
    )
    paired = paired_oos_comparisons(
        result, baseline="baseline", horizon=horizon,
        n_bootstrap=300, random_state=19,
    )
    symbolic = result[result["family"] == "symbolic"]
    ic = float(spearmanr(symbolic["prediction"], symbolic["target"]).statistic)
    return result, {
        "status": "completed",
        "observations": n,
        "oos_observations": len(symbolic),
        "oos_spearman_ic": ic,
        "results": results,
        "paired_comparisons_vs_baseline": paired,
        "selected_expressions": selections,
        "grammar_version": grammar_version,
        "grammar_manifest": grammar_manifest,
        "grammar_sha256": grammar_sha256,
        "grammar_size": len(library),
        "candidate_audit": candidate_audit,
        "search_budget": current_search_budget(),
        "warning": (
            "Within-run candidate and inner-fold search is fingerprinted and "
            "audited; repository-wide trial-family accounting and an untouched "
            "final chronological holdout are still required."
        ),
    }

"""Out-of-sample robustness diagnostics across observed market regimes.

Regime labels must be constructed causally using information available at the
prediction timestamp. This module reports conditional forecast quality; it
does not infer regimes or establish that a regime-conditional signal is
economically tradable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def regime_stability_report(
    predictions: pd.DataFrame,
    *,
    regime_column: str = "regime",
    group_columns: tuple[str, ...] = ("family",),
    min_observations: int = 20,
    net_return_column: str | None = "net_return_bps",
) -> list[dict]:
    """Summarise OOS prediction quality overall and by causal regime.

    Required columns are timestamp, prediction, target, the regime label and
    each group column. If net_return_column exists, its mean and positive
    fraction are reported without reconstructing execution P&L.

    Rows below min_observations are retained with status insufficient_sample.
    Callers must supply regime labels observable at decision time and frozen
    out-of-sample.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    if not isinstance(min_observations, int) or min_observations < 10:
        raise ValueError("min_observations must be an integer of at least 10")
    if not isinstance(regime_column, str) or not regime_column:
        raise ValueError("regime_column must be a non-empty string")
    if len(set(group_columns)) != len(group_columns):
        raise ValueError("group_columns must be unique")
    required = {"timestamp", "prediction", "target", regime_column, *group_columns}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")

    use_net = net_return_column is not None and net_return_column in predictions.columns
    columns = ["timestamp", "prediction", "target", regime_column, *group_columns]
    if use_net:
        columns.append(net_return_column)
    frame = predictions[columns].copy()
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    if use_net:
        frame[net_return_column] = pd.to_numeric(
            frame[net_return_column], errors="coerce"
        )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["timestamp", "prediction", "target", regime_column])
    if frame.empty:
        raise ValueError("no finite prediction/target rows with regime labels")

    records = []
    grouping = list(group_columns)
    group_iter = (
        frame.groupby(grouping, dropna=False, sort=True)
        if grouping else [((), frame)]
    )
    for group_key, group in group_iter:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_meta = dict(zip(group_columns, group_key))
        partitions = [("__all__", group)]
        partitions.extend(
            (regime, part)
            for regime, part in group.groupby(regime_column, dropna=False, sort=True)
        )
        for regime, part in partitions:
            x = part["prediction"].to_numpy(dtype=float)
            y = part["target"].to_numpy(dtype=float)
            n = len(part)
            record = {
                **group_meta,
                "regime": regime,
                "observations": int(n),
                "status": "completed" if n >= min_observations else "insufficient_sample",
                "spearman_ic": np.nan,
                "directional_accuracy": np.nan,
                "mae": np.nan,
                "target_std": np.nan,
            }
            if use_net:
                net = part[net_return_column].to_numpy(dtype=float)
                valid_net = np.isfinite(net)
                record["net_return_observations"] = int(valid_net.sum())
                record["mean_net_return_bps"] = (
                    float(np.mean(net[valid_net])) if valid_net.any() else np.nan
                )
                record["positive_net_fraction"] = (
                    float(np.mean(net[valid_net] > 0)) if valid_net.any() else np.nan
                )
            if n >= min_observations:
                record["target_std"] = float(np.std(y, ddof=1))
                record["mae"] = float(np.mean(np.abs(x - y)))
                record["directional_accuracy"] = float(
                    np.mean(np.sign(x) == np.sign(y))
                )
                if np.ptp(x) > 0 and np.ptp(y) > 0:
                    record["spearman_ic"] = float(spearmanr(x, y).statistic)
            records.append(record)
    return records



def quantile_spread_report(
    predictions: pd.DataFrame,
    *,
    group_columns: tuple[str, ...] = ("family",),
    n_quantiles: int = 5,
    min_observations: int = 50,
) -> list[dict]:
    """Report realised target means by forecast-score quantile and top-bottom spread.

    This is a descriptive OOS sorting diagnostic, not a portfolio backtest.
    Costs, turnover, execution delay and capacity are not applied. Tied scores
    are kept together by qcut; the realised number of buckets can be smaller
    than requested when the score has few unique values.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    if not isinstance(n_quantiles, int) or n_quantiles < 2:
        raise ValueError("n_quantiles must be an integer of at least 2")
    if not isinstance(min_observations, int) or min_observations < n_quantiles:
        raise ValueError("min_observations must be at least n_quantiles")
    if len(set(group_columns)) != len(group_columns):
        raise ValueError("group_columns must be unique")
    required = {"timestamp", "prediction", "target", *group_columns}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")

    frame = predictions[list(required)].copy()
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["timestamp", "prediction", "target"])
    if frame.empty:
        raise ValueError("no finite prediction/target rows")

    grouping = list(group_columns)
    group_iter = (
        frame.groupby(grouping, dropna=False, sort=True)
        if grouping else [((), frame)]
    )
    records = []
    for group_key, group in group_iter:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        metadata = dict(zip(group_columns, group_key))
        n = len(group)
        if n < min_observations:
            records.append({
                **metadata, "bucket": "insufficient_sample",
                "observations": n, "mean_prediction": np.nan,
                "mean_target": np.nan, "top_minus_bottom_target": np.nan,
                "status": "insufficient_sample",
            })
            continue
        unique_scores = int(group["prediction"].nunique())
        if unique_scores < 2:
            records.append({
                **metadata, "bucket": "degenerate_prediction",
                "observations": n, "mean_prediction": float(group["prediction"].mean()),
                "mean_target": float(group["target"].mean()),
                "top_minus_bottom_target": np.nan, "status": "degenerate_prediction",
            })
            continue
        q = min(n_quantiles, unique_scores)
        bucket = pd.qcut(group["prediction"], q=q, labels=False, duplicates="drop")
        work = group.assign(_quantile=bucket).dropna(subset=["_quantile"])
        summaries = (
            work.groupby("_quantile", sort=True)
            .agg(
                observations=("target", "size"),
                mean_prediction=("prediction", "mean"),
                mean_target=("target", "mean"),
            )
            .reset_index()
        )
        if len(summaries) < 2:
            records.append({
                **metadata, "bucket": "degenerate_prediction",
                "observations": n, "mean_prediction": float(group["prediction"].mean()),
                "mean_target": float(group["target"].mean()),
                "top_minus_bottom_target": np.nan, "status": "degenerate_prediction",
            })
            continue
        spread = float(summaries.iloc[-1]["mean_target"] - summaries.iloc[0]["mean_target"])
        for row in summaries.itertuples(index=False):
            records.append({
                **metadata,
                "bucket": f"Q{int(row._0) + 1}",
                "observations": int(row.observations),
                "mean_prediction": float(row.mean_prediction),
                "mean_target": float(row.mean_target),
                "top_minus_bottom_target": np.nan,
                "status": "completed",
            })
        records.append({
            **metadata, "bucket": "top_minus_bottom",
            "observations": int(summaries["observations"].sum()),
            "mean_prediction": np.nan, "mean_target": np.nan,
            "top_minus_bottom_target": spread, "status": "completed",
        })
    return records

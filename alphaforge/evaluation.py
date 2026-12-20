"""Leakage-aware evaluation primitives for research experiments."""
from __future__ import annotations
import numpy as np
import pandas as pd

def purged_walk_forward_splits(n_samples: int, n_splits: int = 5,
                               test_size: int | None = None,
                               embargo: int = 0):
    """Yield expanding splits with a pre-test purge gap.

    The final embargo training observations immediately before each test
    block are excluded. For forward labels of horizon H, set embargo >= H so
    no training label reaches into the first test timestamp.
    """
    if n_samples < 10 or n_splits < 1 or embargo < 0:
        raise ValueError("invalid split configuration")
    if test_size is None:
        test_size = max(1, n_samples // (n_splits + 2))
    first_test = n_samples - n_splits * test_size
    if first_test <= 0:
        raise ValueError("not enough observations for requested folds")
    for fold in range(n_splits):
        start = first_test + fold * test_size
        stop = min(n_samples, start + test_size)
        train_stop = max(0, start - embargo)
        if train_stop:
            yield np.arange(0, train_stop), np.arange(start, stop)

def information_coefficient(prediction: pd.Series, forward_return: pd.Series,
                             method: str = "spearman") -> float:
    """Correlation on aligned, non-missing observations."""
    aligned = pd.concat([prediction.rename("p"), forward_return.rename("r")], axis=1).dropna()
    if len(aligned) < 3:
        return float("nan")
    return float(aligned["p"].corr(aligned["r"], method=method))

def strategy_metrics(signal: pd.Series, forward_return: pd.Series,
                     cost_bps: float = 5.0, periods_per_year: int = 252) -> dict:
    """Lagged signal PnL with turnover costs; diagnostic, not capacity modelling."""
    if cost_bps < 0 or periods_per_year <= 0:
        raise ValueError("invalid cost or annualisation parameter")
    frame = pd.concat([signal.rename("signal"), forward_return.rename("ret")], axis=1).dropna()
    if len(frame) < 3:
        return {"observations": len(frame), "sharpe": np.nan, "net_return": np.nan,
                "turnover": np.nan, "max_drawdown": np.nan}
    position = frame["signal"].shift(1).fillna(0.0).clip(-1, 1)
    turnover = position.diff().abs().fillna(position.abs())
    net = position * frame["ret"] - turnover * cost_bps / 10_000
    vol = net.std(ddof=1)
    sharpe = np.sqrt(periods_per_year) * net.mean() / vol if vol > 0 else np.nan
    wealth = (1 + net).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {"observations": len(frame), "sharpe": float(sharpe),
            "net_return": float(wealth.iloc[-1] - 1),
            "turnover": float(turnover.mean()),
            "max_drawdown": float(drawdown.min())}



def summarize_oos_predictions(
    predictions: pd.DataFrame,
    *,
    group_columns: tuple[str, ...] = ("family",),
    horizon: int = 1,
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 19,
    directional_metric: bool = True,
) -> list[dict]:
    """Apply a common OOS reporting contract to timestamped prediction rows."""
    from scipy.stats import spearmanr
    from alphaforge.falsification import benjamini_hochberg, circular_shift_test
    from alphaforge.statistics import block_bootstrap_ic_ci

    required = {"prediction", "target", "timestamp", *group_columns}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    reports = []
    grouped = predictions.groupby(list(group_columns), dropna=False, sort=True)
    for key, group in grouped:
        group = group.sort_values("timestamp", kind="mergesort")
        x = pd.to_numeric(group["prediction"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(group["target"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x_valid, y_valid = x[valid], y[valid]
        if len(x_valid) < 10 or np.ptp(x_valid) == 0 or np.ptp(y_valid) == 0:
            continue
        if len(x) < horizon:
            raise ValueError(
                "time axis must contain at least horizon observations for "
                "dependence-aware bootstrap inference"
            )
        ic = float(spearmanr(x_valid, y_valid).statistic)
        block_length = min(len(x), max(horizon, 5, 2 * horizon))
        interval = block_bootstrap_ic_ci(
            x, y, block_length=block_length, n_bootstrap=n_bootstrap,
            random_state=random_state,
        )
        null = circular_shift_test(
            x, y, n_permutations=n_permutations,
            min_shift=max(5, 2 * horizon), random_state=random_state,
        )
        fold_ics = []
        if "fold" in group:
            for _, fold_group in group.groupby("fold", sort=True):
                pair = fold_group[["prediction", "target"]].apply(
                    pd.to_numeric, errors="coerce"
                ).dropna()
                if len(pair) >= 10 and pair.nunique().min() > 1:
                    fold_ics.append(float(spearmanr(
                        pair["prediction"], pair["target"]
                    ).statistic))
        label = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_columns, label))
        record.update({
            "observations": int(valid.sum()),
            "time_axis_observations": len(x),
            "spearman_ic": ic,
            "ic_ci_lower": interval["lower"],
            "ic_ci_upper": interval["upper"],
            "ic_block_length": int(block_length),
            "ic_time_axis_observations": int(interval["time_axis_observations"]),
            "shift_test_p": null["p_value"],
            "directional_accuracy": (float((np.sign(x_valid) == np.sign(y_valid)).mean())
                                   if directional_metric else np.nan),
            "mae": float(np.mean(np.abs(x_valid - y_valid))),
            "rmse": float(np.sqrt(np.mean((x_valid - y_valid) ** 2))),
            "fold_count": len(fold_ics),
            "fold_ic_mean": float(np.mean(fold_ics)) if fold_ics else np.nan,
            "fold_ic_std": float(np.std(fold_ics, ddof=1)) if len(fold_ics) > 1 else np.nan,
            "positive_fold_fraction": float(np.mean(np.asarray(fold_ics) > 0)) if fold_ics else np.nan,
        })
        reports.append(record)
    q_values = benjamini_hochberg([item["shift_test_p"] for item in reports])
    for item, q_value in zip(reports, q_values):
        item["bh_q_value"] = float(q_value) if np.isfinite(q_value) else np.nan
    return reports



def paired_oos_comparisons(
    predictions: pd.DataFrame,
    *,
    baseline: str,
    family_column: str = "family",
    horizon: int = 1,
    n_bootstrap: int = 500,
    random_state: int = 19,
) -> list[dict]:
    """Compare each OOS model family with a baseline on matched timestamps.

    Reports paired differences in Spearman IC using a moving-block bootstrap.
    Comparisons are restricted to common timestamps and identical realised
    targets; this avoids attributing sample-composition changes to a model.
    """
    from alphaforge.statistics import paired_block_bootstrap_ic_difference

    required = {family_column, "timestamp", "prediction", "target"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    base = predictions.loc[predictions[family_column] == baseline,
                           ["timestamp", "prediction", "target"]].copy()
    if base.empty:
        raise ValueError(f"baseline family {baseline!r} not found")
    if base["timestamp"].duplicated().any():
        raise ValueError("baseline must have one prediction per timestamp")
    results = []
    for family in sorted(predictions[family_column].dropna().unique()):
        if family == baseline:
            continue
        challenger = predictions.loc[
            predictions[family_column] == family,
            ["timestamp", "prediction", "target"],
        ].copy()
        if challenger["timestamp"].duplicated().any():
            raise ValueError(f"family {family!r} has duplicate timestamps")
        aligned = base.merge(
            challenger, on="timestamp", how="outer",
            suffixes=("_base", "_challenger"),
        ).sort_values("timestamp", kind="mergesort")
        if aligned.empty:
            continue
        target_base = aligned["target_base"].to_numpy(dtype=float)
        target_challenger = aligned["target_challenger"].to_numpy(dtype=float)
        both_targets = np.isfinite(target_base) & np.isfinite(target_challenger)
        same_target = both_targets & np.isclose(
            target_base, target_challenger, rtol=1e-10, atol=1e-12
        )
        # Keep the full union time axis. Missing or mismatched predictions stay
        # as NaN so the moving-block bootstrap cannot bridge those gaps.
        aligned.loc[~same_target, [
            "prediction_base", "prediction_challenger", "target_base"
        ]] = np.nan
        if int(same_target.sum()) < 10 or len(aligned) < horizon:
            continue
        block_length = min(len(aligned), max(horizon, 5, 2 * horizon))
        interval = paired_block_bootstrap_ic_difference(
            aligned["prediction_challenger"], aligned["prediction_base"],
            aligned["target_base"], block_length=block_length,
            n_bootstrap=n_bootstrap, random_state=random_state,
        )
        results.append({
            "baseline": baseline,
            "challenger": family,
            "observations": interval["observations"],
            "time_axis_observations": len(aligned),
            "delta_spearman_ic": interval["estimate"],
            "delta_ic_ci_lower": interval["lower"],
            "delta_ic_ci_upper": interval["upper"],
            "p_value": interval["p_value"],
            "block_length": block_length,
        })
    return results



def summarize_multi_horizon_predictions(
    predictions: pd.DataFrame,
    *,
    horizon_column: str = "horizon_bars",
    group_columns: tuple[str, ...] = ("family",),
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 19,
) -> list[dict]:
    """Summarise OOS forecasts by horizon with one BH family across all horizons.

    Input must contain one row per timestamp/horizon/group combination. The
    horizon is measured in the caller's native observation units (e.g. event
    bars or trading sessions); horizons from different sampling schemes must
    not be mixed in one report.
    """
    from alphaforge.falsification import benjamini_hochberg

    required = {"timestamp", "prediction", "target", horizon_column, *group_columns}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("predictions must not be empty")
    if not group_columns or group_columns[0] != "family":
        raise ValueError("group_columns must start with 'family'")
    frame = predictions.copy()
    horizon_values = pd.to_numeric(frame[horizon_column], errors="coerce")
    if (horizon_values.isna().any() or not np.isfinite(horizon_values).all()
            or (horizon_values < 1).any()
            or not np.equal(horizon_values, np.floor(horizon_values)).all()):
        raise ValueError("horizons must be finite positive integers")
    frame[horizon_column] = horizon_values.astype(int)
    identity = [horizon_column, "timestamp", *group_columns]
    if frame.duplicated(identity).any():
        raise ValueError("duplicate timestamp/horizon/group prediction rows")

    records = []
    for horizon, horizon_frame in frame.groupby(horizon_column, sort=True):
        summaries = summarize_oos_predictions(
            horizon_frame,
            group_columns=group_columns,
            horizon=int(horizon),
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        for record in summaries:
            records.append({horizon_column: int(horizon), **record})

    # Recompute adjustment over the full horizon × model/family search family.
    p_values = [row["shift_test_p"] for row in records]
    q_values = benjamini_hochberg(p_values)
    for row, q_value in zip(records, q_values):
        row["bh_q_value"] = float(q_value) if np.isfinite(q_value) else np.nan
    return records


def summarize_research_suite_predictions(
    predictions: pd.DataFrame,
    *,
    experiment_column: str = "experiment",
    sampling_unit_column: str = "sampling_unit",
    horizon_column: str = "horizon_bars",
    group_columns: tuple[str, ...] = ("family",),
    baseline: str = "baseline",
    n_bootstrap: int = 300,
    n_permutations: int = 499,
    random_state: int = 19,
) -> tuple[list[dict], list[dict]]:
    """Evaluate several experiments with multiplicity controlled by sampling unit.

    Each row must be a frozen OOS prediction. Experiments are scored separately
    because their feature construction and target mechanisms differ. BH
    correction is then applied jointly across every reported experiment,
    horizon and model family within each sampling unit. Event-time bars and
    clock-time bars are never placed in the same correction family.

    Paired comparisons are computed only within each experiment/horizon and
    use that experiment's declared baseline family. The helper does not pool
    raw predictions across hypotheses or imply that IC values are economically
    interchangeable across targets.
    """
    required = {
        "timestamp", "prediction", "target", experiment_column,
        sampling_unit_column, horizon_column, *group_columns,
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("predictions must not be empty")
    frame = predictions.copy()
    horizons = pd.to_numeric(frame[horizon_column], errors="coerce")
    if (horizons.isna().any() or not np.isfinite(horizons).all()
            or (horizons < 1).any()
            or not np.equal(horizons, np.floor(horizons)).all()):
        raise ValueError("horizons must be finite positive integers")
    frame[horizon_column] = horizons.astype(int)
    identity = [
        experiment_column, sampling_unit_column, horizon_column,
        "timestamp", *group_columns,
    ]
    if frame.duplicated(identity).any():
        raise ValueError("duplicate experiment/sampling-unit/horizon prediction rows")
    if frame[[experiment_column, sampling_unit_column]].isna().any().any():
        raise ValueError("experiment and sampling unit labels must be present")

    summaries: list[dict] = []
    paired: list[dict] = []
    keys = [experiment_column, sampling_unit_column, horizon_column]
    for (experiment, sampling_unit, horizon), group in frame.groupby(
        keys, dropna=False, sort=True
    ):
        result = summarize_oos_predictions(
            group,
            group_columns=group_columns,
            horizon=int(horizon),
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        for record in result:
            summaries.append({
                experiment_column: experiment,
                sampling_unit_column: sampling_unit,
                horizon_column: int(horizon),
                **record,
            })
        strata_columns = group_columns[1:]
        strata_groups = (
            group.groupby(list(strata_columns), dropna=False, sort=True)
            if strata_columns else [((), group)]
        )
        for strata_key, strata_frame in strata_groups:
            if not isinstance(strata_key, tuple):
                strata_key = (strata_key,)
            strata_metadata = dict(zip(strata_columns, strata_key))
            if baseline not in set(strata_frame["family"].dropna()):
                continue
            comparisons = paired_oos_comparisons(
                strata_frame,
                baseline=baseline,
                family_column="family",
                horizon=int(horizon),
                n_bootstrap=max(100, n_bootstrap),
                random_state=random_state,
            )
            paired.extend({
                experiment_column: experiment,
                sampling_unit_column: sampling_unit,
                horizon_column: int(horizon),
                **strata_metadata,
                **record,
            } for record in comparisons)

    # Correct across the complete experiment × horizon × family search set,
    # but keep event-time and clock-time units separate.
    from alphaforge.falsification import benjamini_hochberg
    for sampling_unit in frame[sampling_unit_column].dropna().unique():
        indices = [
            index for index, row in enumerate(summaries)
            if row[sampling_unit_column] == sampling_unit
        ]
        q_values = benjamini_hochberg([
            summaries[index]["shift_test_p"] for index in indices
        ])
        for index, q_value in zip(indices, q_values):
            summaries[index]["bh_q_value"] = (
                float(q_value) if np.isfinite(q_value) else np.nan
            )
    return summaries, paired



def paired_multi_horizon_comparisons(
    predictions: pd.DataFrame,
    *,
    baseline: str,
    horizon_column: str = "horizon_bars",
    family_column: str = "family",
    strata_columns: tuple[str, ...] = ("model",),
    n_bootstrap: int = 500,
    random_state: int = 19,
) -> list[dict]:
    """Compare each family with a baseline separately at every horizon/stratum."""
    required = {
        "timestamp", "prediction", "target", horizon_column,
        family_column, *strata_columns,
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    frame = predictions.copy()
    horizons = pd.to_numeric(frame[horizon_column], errors="coerce")
    if (horizons.isna().any() or not np.isfinite(horizons).all()
            or (horizons < 1).any()
            or not np.equal(horizons, np.floor(horizons)).all()):
        raise ValueError("horizons must be finite positive integers")
    frame[horizon_column] = horizons.astype(int)
    identity = [horizon_column, "timestamp", family_column, *strata_columns]
    if frame.duplicated(identity).any():
        raise ValueError("duplicate timestamp/horizon/family/stratum rows")

    records = []
    for horizon, horizon_frame in frame.groupby(horizon_column, sort=True):
        strata = list(strata_columns)
        groups = (
            horizon_frame.groupby(strata, dropna=False, sort=True)
            if strata else [((), horizon_frame)]
        )
        for key, group in groups:
            if not isinstance(key, tuple):
                key = (key,)
            metadata = dict(zip(strata_columns, key))
            comparisons = paired_oos_comparisons(
                group, baseline=baseline, family_column=family_column,
                horizon=int(horizon), n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
            records.extend({
                horizon_column: int(horizon), **metadata, **comparison,
            } for comparison in comparisons)
    return records

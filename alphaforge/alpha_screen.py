"""Economic screening of matched out-of-sample alpha predictions.

This module converts already-generated OOS forecasts into a transparent,
cost-sensitive single-asset trading screen. It does not train models, tune
thresholds, or promote a strategy to confirmatory status.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alphaforge.execution import simulate_execution


DEFAULT_COST_SCENARIOS = (
    {
        "name": "optimistic",
        "fee_bps": 0.5,
        "half_spread_bps": 1.0,
        "slippage_bps": 0.5,
        "impact_coefficient_bps": 5.0,
    },
    {
        "name": "base",
        "fee_bps": 1.0,
        "half_spread_bps": 2.0,
        "slippage_bps": 1.0,
        "impact_coefficient_bps": 10.0,
    },
    {
        "name": "stressed",
        "fee_bps": 2.0,
        "half_spread_bps": 4.0,
        "slippage_bps": 2.0,
        "impact_coefficient_bps": 20.0,
    },
)


def screen_oos_candidates(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    family_column: str = "family",
    prediction_column: str = "prediction",
    timestamp_column: str = "timestamp",
    baseline: str = "baseline",
    cost_scenarios: Sequence[Mapping[str, float | str]] = DEFAULT_COST_SCENARIOS,
    execution_delay: int = 1,
    holding_period_bars: int = 1,
    capital: float = 100_000.0,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate matched OOS prediction families under explicit cost scenarios.

    All families must share the same timestamp set. This prevents a candidate
    from appearing superior merely because it was evaluated on easier dates.
    Each forecast is held for holding_period_bars using overlapping equal-
    weight cohorts, with the resulting exposure netted before costs. Event-time
    observations are irregularly spaced, so Sharpe is reported per bar and
    deliberately not annualised.

    A screen pass is exploratory: positive net compounded return and better
    net return than the named baseline in every supplied cost scenario. It is
    not a statistical or confirmatory alpha declaration.
    """
    required = {family_column, prediction_column, timestamp_column}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"predictions missing columns: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("predictions must not be empty")
    if not cost_scenarios:
        raise ValueError("at least one cost scenario is required")
    if execution_delay < 0 or holding_period_bars < 1 or capital <= 0:
        raise ValueError(
            "execution_delay must be non-negative; holding period and capital positive"
        )

    frame = predictions[[family_column, prediction_column, timestamp_column]].copy()
    if frame[[family_column, timestamp_column]].isna().any().any():
        raise ValueError("family and timestamp values must be present")
    frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], utc=True)
    frame[prediction_column] = pd.to_numeric(
        frame[prediction_column], errors="coerce"
    )
    if not np.isfinite(frame[prediction_column].to_numpy(dtype=float)).all():
        raise ValueError("predictions must be finite numeric values")
    if frame.duplicated([family_column, timestamp_column]).any():
        raise ValueError("each family must have unique prediction timestamps")

    families = sorted(frame[family_column].astype(str).unique())
    if baseline not in families:
        raise ValueError(f"baseline family {baseline!r} not found")
    timestamp_sets = {
        family: set(frame.loc[frame[family_column].astype(str) == family, timestamp_column])
        for family in families
    }
    baseline_timestamps = timestamp_sets[baseline]
    if any(values != baseline_timestamps for values in timestamp_sets.values()):
        raise ValueError("all prediction families must share identical timestamps")

    scenario_names = [str(item.get("name", "")) for item in cost_scenarios]
    if any(not name for name in scenario_names) or len(set(scenario_names)) != len(scenario_names):
        raise ValueError("cost scenario names must be non-empty and unique")

    records: list[dict] = []
    for scenario in cost_scenarios:
        kwargs = {
            key: float(scenario[key])
            for key in (
                "fee_bps", "half_spread_bps", "slippage_bps",
                "impact_coefficient_bps",
            )
            if key in scenario
        }
        scenario_name = str(scenario["name"])
        scenario_metrics: dict[str, dict] = {}
        scenario_paths: dict[str, pd.DataFrame] = {}
        for family in families:
            selected = frame.loc[
                frame[family_column].astype(str) == family,
                [timestamp_column, prediction_column],
            ].rename(columns={
                timestamp_column: "timestamp",
                prediction_column: "prediction",
            })
            path, metrics = simulate_execution(
                selected,
                prices,
                execution_delay=execution_delay,
                holding_period_bars=holding_period_bars,
                capital=capital,
                position_mode="sign",
                **kwargs,
            )
            scenario_metrics[family] = metrics
            scenario_paths[family] = path

        baseline_metrics = scenario_metrics[baseline]
        baseline_return = baseline_metrics.get("net_return", np.nan)
        for family in families:
            metrics = scenario_metrics[family]
            path = scenario_paths[family]
            net_return = metrics.get("net_return", np.nan)
            net_pnl = path["net_pnl"] if not path.empty else pd.Series(dtype=float)
            std = net_pnl.std(ddof=1)
            per_bar_sharpe = (
                float(net_pnl.mean() / std)
                if len(net_pnl) > 1 and np.isfinite(std) and std > 0
                else np.nan
            )
            records.append({
                "family": family,
                "scenario": scenario_name,
                "observations": metrics.get("observations", 0),
                "gross_return": metrics.get("gross_return", np.nan),
                "net_return": net_return,
                "baseline_net_return": baseline_return,
                "net_return_vs_baseline": (
                    net_return - baseline_return
                    if np.isfinite(net_return) and np.isfinite(baseline_return)
                    else np.nan
                ),
                "per_bar_sharpe": per_bar_sharpe,
                "max_drawdown": metrics.get("max_drawdown", np.nan),
                "total_turnover": metrics.get("total_turnover", np.nan),
                "total_cost_return": metrics.get("total_cost_return", np.nan),
                "impact_modelled": metrics.get("impact_modelled", False),
                "execution_delay_bars": execution_delay,
                "holding_period_bars": holding_period_bars,
            })

    results = pd.DataFrame(records)
    candidate_rows = results[results["family"] != baseline]
    passes = {}
    for family, group in candidate_rows.groupby("family"):
        valid = group["net_return"].notna() & group["net_return_vs_baseline"].notna()
        passes[family] = bool(
            valid.all()
            and (group.loc[valid, "net_return"] > 0).all()
            and (group.loc[valid, "net_return_vs_baseline"] > 0).all()
        )
    results["screen_pass"] = results["family"].map(passes).fillna(False).astype(bool)
    summary = {
        "status": "completed",
        "baseline": baseline,
        "families": families,
        "cost_scenarios": scenario_names,
        "cost_scenario_parameters": [dict(item) for item in cost_scenarios],
        "execution_delay_bars": execution_delay,
        "holding_period_bars": holding_period_bars,
        "capital": float(capital),
        "screen_pass_families": [family for family, passed in passes.items() if passed],
        "interpretation": (
            "Exploratory economic screen only. A pass is not proof of alpha; "
            "confirmatory holdout, selection-bias control, capacity analysis "
            "and independently calibrated costs remain necessary."
        ),
    }
    return results, summary

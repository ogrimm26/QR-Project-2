"""Run H02 entropy forecasts through a matched cost-sensitive execution screen."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from alphaforge.alpha_screen import screen_oos_candidates
from alphaforge.experiments import aggregate_trade_bars, run_entropy_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate H02 entropy/flow forecasts and their net economics."
    )
    parser.add_argument("--trades", required=True, help="Input CSV or Parquet trade file.")
    parser.add_argument("--output-dir", default="artifacts/h02_economics")
    parser.add_argument("--bar-seconds", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--execution-delay", type=int, default=1)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--min-train-bars", type=int, default=50)
    parser.add_argument("--capital", type=float, default=100_000.0)
    args = parser.parse_args()

    input_path = Path(args.trades)
    if input_path.suffix.lower() == ".csv":
        trades = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".parquet", ".pq"}:
        trades = pd.read_parquet(input_path)
    else:
        raise ValueError("Input trades must be CSV or Parquet.")

    digest = hashlib.sha256()
    with input_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)

    predictions, research_report = run_entropy_experiment(
        trades,
        bar_seconds=args.bar_seconds,
        horizon=args.horizon,
        n_splits=args.splits,
        min_train_bars=args.min_train_bars,
        execution_delay=args.execution_delay,
    )
    timestamps = pd.to_datetime(trades["timestamp"], utc=True, errors="coerce")
    research_report["data_provenance"] = {
        "input_filename": input_path.name,
        "sha256": digest.hexdigest(),
        "file_size_bytes": input_path.stat().st_size,
        "trade_rows": int(len(trades)),
        "timestamp_min_utc": timestamps.min().isoformat(),
        "timestamp_max_utc": timestamps.max().isoformat(),
        "bar_seconds": args.bar_seconds,
        "forecast_horizon_bars": args.horizon,
        "execution_delay_bars": args.execution_delay,
        "holding_period_bars": args.horizon,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "oos_predictions.csv", index=False)
    with (output_dir / "research_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(research_report, handle, indent=2, default=str, allow_nan=True)

    if predictions.empty:
        print("H02 returned no OOS predictions; economic screen skipped.")
        return

    # H02 retains final rows with unobservable labels for time-axis inference.
    # They must not enter the economic screen because their full holding period
    # has not yet been observed.
    economic_predictions = predictions.dropna(subset=["target"]).copy()
    bars = aggregate_trade_bars(trades, bar_seconds=args.bar_seconds)
    prices = bars[["close", "volume"]].rename_axis("timestamp").reset_index()

    result_frames = []
    screen_reports = {}
    for model_name in sorted(economic_predictions["model"].unique()):
        model_frame = economic_predictions.loc[
            economic_predictions["model"] == model_name
        ].copy()
        for baseline in ("momentum", "flow"):
            results, summary = screen_oos_candidates(
                model_frame,
                prices,
                baseline=baseline,
                execution_delay=args.execution_delay,
                holding_period_bars=args.horizon,
                capital=args.capital,
            )
            results["model"] = model_name
            results["comparison_baseline"] = baseline
            result_frames.append(results)
            screen_reports[f"{model_name}_vs_{baseline}"] = summary

    economic_results = pd.concat(result_frames, ignore_index=True)
    economic_report = {
        "status": "completed",
        "horizon_bars": args.horizon,
        "execution_delay_bars": args.execution_delay,
        "holding_period_bars": args.horizon,
        "capital": args.capital,
        "data_sha256": digest.hexdigest(),
        "model_baseline_screens": screen_reports,
        "screen_pass_count": int(economic_results.loc[
            economic_results["screen_pass"].astype(bool),
            ["family", "model", "comparison_baseline"],
        ].drop_duplicates().shape[0]),
    }
    economic_results.to_csv(output_dir / "economic_screen.csv", index=False)
    with (output_dir / "economic_screen_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(economic_report, handle, indent=2, default=str, allow_nan=True)

    print(economic_results.to_string(index=False))
    print(f"\nReports written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()

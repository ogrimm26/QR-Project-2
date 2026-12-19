"""Run H21-H23 and screen their matched OOS forecasts for economic viability."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from alphaforge.alpha_screen import screen_oos_candidates
from alphaforge.h21_flow_regime import (
    build_flow_regime_features,
    run_flow_regime_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the H21-H23 OOS suite and cost-sensitive alpha screen."
    )
    parser.add_argument("--trades", required=True, help="Input CSV or Parquet trade file.")
    parser.add_argument("--output-dir", default="artifacts/alpha_screen")
    parser.add_argument("--bar-seconds", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--min-train-bars", type=int, default=80)
    parser.add_argument("--state-window", type=int, default=120)
    parser.add_argument("--min-periods", type=int, default=40)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--execution-delay", type=int, default=1)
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

    predictions, research_report = run_flow_regime_suite(
        trades,
        bar_seconds=args.bar_seconds,
        horizon=args.horizon,
        n_splits=args.splits,
        min_train_bars=args.min_train_bars,
        state_window=args.state_window,
        min_periods=args.min_periods,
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
        "data_source": "Input trade file; Binance Public Data archive in the CI pilot.",
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "oos_predictions.csv", index=False)
    with (output_dir / "research_report.json").open("w", encoding="utf-8") as handle:
        json.dump(research_report, handle, indent=2, default=str, allow_nan=True)

    if predictions.empty:
        print("Research suite returned no OOS predictions; economic screen skipped.")
        return

    bars = build_flow_regime_features(
        trades,
        bar_seconds=args.bar_seconds,
        state_window=args.state_window,
        min_periods=args.min_periods,
    )
    prices = bars[["close", "volume"]].rename_axis("timestamp").reset_index()
    results, screen_report = screen_oos_candidates(
        predictions,
        prices,
        capital=args.capital,
        execution_delay=args.execution_delay,
        holding_period_bars=args.horizon,
    )
    screen_report["data_sha256"] = digest.hexdigest()
    results.to_csv(output_dir / "economic_screen.csv", index=False)
    with (output_dir / "economic_screen_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(screen_report, handle, indent=2, default=str, allow_nan=True)

    print(results.to_string(index=False))
    print(f"\nReports written to {output_dir.resolve()}")
    if screen_report["screen_pass_families"]:
        print("Exploratory screen-pass families:", screen_report["screen_pass_families"])
    else:
        print("No candidate passed every supplied cost scenario.")


if __name__ == "__main__":
    main()

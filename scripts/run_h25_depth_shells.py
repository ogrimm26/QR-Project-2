"""Run the H25 disjoint depth-shell study on a saved microstructure panel."""
from __future__ import annotations

import argparse

from alphaforge.h25_runner import run_h25_from_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run H25 with reproducible OOS predictions and inference artifacts."
    )
    parser.add_argument("--panel", required=True, help="Input CSV or Parquet panel.")
    parser.add_argument("--output-dir", default="artifacts/h25_depth_shells")
    parser.add_argument("--horizons", default="1,5,10")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--min-train-bars", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=499)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    horizons = tuple(int(value) for value in args.horizons.split(",") if value.strip())
    report = run_h25_from_file(
        args.panel,
        args.output_dir,
        horizons_bars=horizons,
        n_splits=args.splits,
        min_train_bars=args.min_train_bars,
        n_bootstrap=args.bootstrap,
        n_permutations=args.permutations,
        random_state=args.seed,
    )
    print(
        f"H25 {report['status']}: {report['symbol']} | "
        f"{report.get('result_count', 0)} model-horizon summaries | "
        f"{report.get('primary_comparison_count', 0)} primary comparisons"
    )
    print(f"Artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Run H25 jointly across multiple symbol panels."""
from __future__ import annotations

import argparse

from alphaforge.h25_runner import run_h25_multi_symbol


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run H25 across symbols with one global multiplicity correction."
    )
    parser.add_argument(
        "--panel", action="append", required=True,
        help="Single-symbol CSV or Parquet panel; repeat for each symbol.",
    )
    parser.add_argument("--output-dir", default="artifacts/h25_multisymbol")
    parser.add_argument("--horizons", default="1,5,10")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--min-train-bars", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=499)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    horizons = tuple(int(value) for value in args.horizons.split(",") if value.strip())
    report = run_h25_multi_symbol(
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
        f"H25 joint inference: {report['symbol_count']} symbols, "
        f"{report['primary_comparison_count']} primary comparisons, "
        f"{report['primary_global_by_significant']} BY-significant."
    )
    print(f"Artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()

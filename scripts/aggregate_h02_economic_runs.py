"""Aggregate the full ALPHA-005 H02 multi-asset/multi-horizon suite."""
from __future__ import annotations

import argparse
from pathlib import Path

from alphaforge.h02_reporting import aggregate_h02_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply global BH correction across all H02 economic runs."
    )
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/h02_aggregate")
    parser.add_argument("--expected-reports", type=int, default=12)
    args = parser.parse_args()
    summary = aggregate_h02_artifacts(
        Path(args.artifacts_dir),
        Path(args.output_dir),
        expected_report_count=args.expected_reports,
    )
    print(summary)


if __name__ == "__main__":
    main()

"""Aggregate ALPHA-004 H22 per-cell artifacts into one inferential family."""
from __future__ import annotations

import argparse
from pathlib import Path

from alphaforge.h22_reporting import aggregate_h22_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply global BH correction across all H22 cells and families."
    )
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/h22_aggregate")
    parser.add_argument("--expected-reports", type=int, default=8)
    args = parser.parse_args()
    summary = aggregate_h22_artifacts(
        Path(args.artifacts_dir),
        Path(args.output_dir),
        expected_report_count=args.expected_reports,
    )
    print(summary)


if __name__ == "__main__":
    main()

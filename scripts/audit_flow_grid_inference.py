"""Recompute suite-wide BH corrections for ALPHA-002 and ALPHA-003."""
from __future__ import annotations

import argparse
from pathlib import Path

from alphaforge.flow_grid_reporting import aggregate_flow_grid


STUDIES = {
    "alpha002": {
        "study_id": "ALPHA-002",
        "expected_report_count": 4,
        "expected_horizon_counts": {1: 4},
    },
    "alpha003": {
        "study_id": "ALPHA-003",
        "expected_report_count": 8,
        "expected_horizon_counts": {5: 4, 10: 4},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply one BH correction across all H21-H23 study cells."
    )
    parser.add_argument("--study", choices=sorted(STUDIES), required=True)
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = STUDIES[args.study]
    output = args.output_dir or f"artifacts/{args.study}_global_inference"
    summary = aggregate_flow_grid(
        Path(args.artifacts_dir),
        Path(output),
        **config,
    )
    print(summary)


if __name__ == "__main__":
    main()

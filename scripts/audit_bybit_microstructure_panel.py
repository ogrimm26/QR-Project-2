"""Audit coverage and data quality of a saved Bybit microstructure panel."""
from __future__ import annotations

import argparse

from alphaforge.bybit_panel_audit import audit_bybit_panel_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Bybit panel regularity, daily coverage, book validity, "
            "staleness and depth-shell completeness."
        )
    )
    parser.add_argument("--panel", required=True, help="Input CSV or Parquet panel.")
    parser.add_argument(
        "--output-dir", default="artifacts/bybit_panel_audit",
        help="Directory for JSON and daily coverage CSV reports.",
    )
    parser.add_argument(
        "--tolerance-ms", type=int, default=None,
        help="Optional maximum acceptable book age for warning diagnostics.",
    )
    args = parser.parse_args()

    report = audit_bybit_panel_file(
        args.panel,
        args.output_dir,
        expected_tolerance_ms=args.tolerance_ms,
    )
    print(
        f"Panel audit {report['status']}: {report['symbol']} | "
        f"{report['panel_rows']:,} rows | "
        f"valid book {report['valid_book_fraction']:.1%} | "
        f"five-shell complete {report['complete_five_shell_fraction']:.1%}"
    )
    print(f"H25 regular-grid ready: {report['h25_grid_ready']}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Audit artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()

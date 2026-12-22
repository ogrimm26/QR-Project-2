import numpy as np
import pandas as pd
import pytest

from alphaforge.bybit_panel_audit import (
    audit_bybit_microstructure_panel,
    audit_bybit_panel_file,
)


def _panel(timestamps=(1000, 2000, 3000, 4000)):
    rows = []
    for index, timestamp in enumerate(timestamps):
        row = {
            "symbol": "BTCUSDT",
            "decision_timestamp_ms": timestamp,
            "bar_seconds": 1,
            "book_valid": True,
            "book_age_ms": 250.0 + index,
            "trade_bar_observed": index != 1,
            "trade_count": 2 if index != 1 else 0,
            "volume": 1.5 if index != 1 else 0.0,
        }
        for lower, upper in ((1, 1), (2, 5), (6, 10), (11, 50), (51, 100)):
            row[f"depth_shell_{lower}_{upper}_imbalance"] = 0.01 * index
        rows.append(row)
    return pd.DataFrame(rows)


def test_panel_audit_reports_regular_grid_and_daily_coverage():
    report = audit_bybit_microstructure_panel(_panel())

    assert report["status"] == "completed"
    assert report["symbol"] == "BTCUSDT"
    assert report["regular_bar_grid"]
    assert report["h25_grid_ready"]
    assert report["panel_rows"] == 4
    assert report["missing_rows_inside_observed_span"] == 0
    assert report["valid_book_fraction"] == 1.0
    assert report["complete_five_shell_fraction"] == 1.0
    assert report["daily_coverage"][0]["rows_in_observed_panel"] == 4
    assert report["daily_coverage"][0]["fraction_of_full_utc_day_represented"] == pytest.approx(
        4 / 86400
    )


def test_panel_audit_flags_grid_gaps_and_does_not_repair_them():
    report = audit_bybit_microstructure_panel(
        _panel((1000, 2000, 4000, 5000))
    )

    assert not report["regular_bar_grid"]
    assert not report["h25_grid_ready"]
    assert "decision timestamps are not a complete regular bar grid" in report["warnings"]


def test_panel_audit_flags_duplicate_timestamps():
    report = audit_bybit_microstructure_panel(
        _panel((1000, 2000, 2000, 3000))
    )

    assert report["duplicate_timestamp_rows"] == 1
    assert not report["h25_grid_ready"]


def test_panel_audit_reports_invalid_books_and_incomplete_shells():
    panel = _panel()
    panel.loc[1, "book_valid"] = False
    panel.loc[2, "depth_shell_51_100_imbalance"] = np.nan

    report = audit_bybit_microstructure_panel(panel, expected_tolerance_ms=1000)

    assert report["valid_book_fraction"] == 0.75
    assert report["complete_five_shell_fraction"] == 0.75
    assert report["complete_five_shell_fraction_on_valid_books"] == pytest.approx(2 / 3)
    assert "valid-book fraction is below 95%" in report["warnings"]


def test_panel_audit_flags_stale_valid_book_rows():
    panel = _panel()
    panel.loc[2, "book_age_ms"] = 1500

    report = audit_bybit_microstructure_panel(panel, expected_tolerance_ms=1000)

    assert any("1 valid-book rows exceed" in warning for warning in report["warnings"])


def test_panel_audit_rejects_multiple_symbols_and_missing_columns():
    panel = _panel()
    panel.loc[0, "symbol"] = "ETHUSDT"
    with pytest.raises(ValueError, match="exactly one"):
        audit_bybit_microstructure_panel(panel)

    with pytest.raises(ValueError, match="missing audit columns"):
        audit_bybit_microstructure_panel(_panel().drop(columns=["book_age_ms"]))


def test_panel_audit_file_writes_provenance_and_daily_report(tmp_path):
    source = tmp_path / "panel.csv"
    _panel().to_csv(source, index=False)
    output = tmp_path / "audit"

    report = audit_bybit_panel_file(source, output)

    assert report["source"]["filename"] == "panel.csv"
    assert len(report["source"]["sha256"]) == 64
    assert (output / "bybit_panel_audit.json").exists()
    daily = pd.read_csv(output / "bybit_daily_coverage.csv")
    assert daily.loc[0, "rows_in_observed_panel"] == 4


def test_panel_audit_flags_missing_age_on_declared_valid_book():
    panel = _panel()
    panel.loc[1, "book_age_ms"] = np.nan
    panel.loc[2, "book_age_ms"] = np.inf

    report = audit_bybit_microstructure_panel(panel, expected_tolerance_ms=1000)

    assert report["valid_book_rows_missing_or_nonfinite_age"] == 2
    assert report["median_valid_book_age_ms"] == pytest.approx(251.5)
    assert any("2 valid-book rows have missing or non-finite book age" in warning
               for warning in report["warnings"])



def test_panel_audit_parses_string_booleans_without_truthiness_errors():
    panel = _panel()
    panel["book_valid"] = ["True", "False", "True", "True"]
    panel["trade_bar_observed"] = ["True", "False", "True", "True"]

    report = audit_bybit_microstructure_panel(panel)

    assert report["valid_book_rows"] == 3
    assert report["valid_book_fraction"] == pytest.approx(0.75)
    assert report["daily_coverage"][0]["trade_observed_rows"] == 3


def test_panel_audit_rejects_unknown_boolean_tokens_and_blank_symbols():
    panel = _panel()
    panel["book_valid"] = ["True", "sometimes", "True", "True"]
    with pytest.raises(ValueError, match="book_valid must contain boolean values"):
        audit_bybit_microstructure_panel(panel)

    panel = _panel()
    panel.loc[0, "symbol"] = "   "
    with pytest.raises(ValueError, match="exactly one non-null symbol"):
        audit_bybit_microstructure_panel(panel)

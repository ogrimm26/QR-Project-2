import json

import numpy as np
import pandas as pd
import pytest

from alphaforge.h25_depth_shells import DEPTH_SHELLS
from alphaforge.h25_runner import load_h25_panel, run_h25_from_file


def _panel(n=900, seed=51):
    rng = np.random.default_rng(seed)
    latent = np.zeros(n)
    for index in range(1, n):
        latent[index] = 0.6 * latent[index - 1] + rng.normal(scale=0.5)
    returns = rng.normal(scale=0.0001, size=n)
    returns[1:] += 0.0002 * np.tanh(latent[:-1])
    mid = 100 * np.exp(np.cumsum(returns))
    frame = pd.DataFrame({
        "symbol": "BTCUSDT",
        "decision_timestamp_ms": 1_800_000_000_000 + np.arange(n) * 1000,
        "bar_seconds": 1,
        "mid_price": mid,
        "book_valid": True,
        "book_age_ms": rng.uniform(10, 150, n),
        "spread_bps": rng.uniform(0.5, 2.0, n),
        "microprice_basis_points": rng.normal(size=n),
        "signed_volume": rng.normal(size=n),
        "non_rpi_signed_volume": rng.normal(size=n),
        "unknown_rpi_signed_volume": rng.normal(scale=0.1, size=n),
        "signed_trade_count": rng.normal(size=n),
        "trade_count": rng.poisson(8, n),
        "volume": rng.lognormal(1.0, 0.2, n),
    })
    for lower, upper in DEPTH_SHELLS:
        frame[f"depth_shell_{lower}_{upper}_imbalance"] = (
            np.tanh(latent) if (lower, upper) == (11, 50) else rng.normal(size=n)
        )
    return frame


def test_h25_runner_writes_reproducible_artifact_set(tmp_path):
    source = tmp_path / "panel.csv"
    output = tmp_path / "artifacts"
    _panel().to_csv(source, index=False)

    report = run_h25_from_file(
        source, output, horizons_bars=(1,), n_splits=3,
        min_train_bars=100, n_bootstrap=100, n_permutations=59,
    )

    assert report["status"] == "completed"
    provenance = report["data_provenance"]
    assert provenance["input_filename"] == "panel.csv"
    assert len(provenance["sha256"]) == 64
    assert provenance["panel_rows"] == 900
    expected = {
        "oos_predictions.csv",
        "model_summary.csv",
        "paired_comparisons_vs_trade_flow.csv",
        "paired_comparisons_vs_price_quote.csv",
        "h25_report.json",
    }
    assert {path.name for path in output.iterdir()} == expected
    saved = json.loads((output / "h25_report.json").read_text())
    assert saved["data_provenance"] == provenance
    assert len(pd.read_csv(output / "oos_predictions.csv")) > 0


def test_h25_panel_loader_rejects_unknown_and_empty_inputs(tmp_path):
    unknown = tmp_path / "panel.txt"
    unknown.write_text("not a panel")
    with pytest.raises(ValueError, match="CSV or Parquet"):
        load_h25_panel(unknown)

    empty = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(empty, index=False)
    with pytest.raises(ValueError, match="empty"):
        load_h25_panel(empty)

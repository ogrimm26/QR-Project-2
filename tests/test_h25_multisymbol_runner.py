import json

import numpy as np
import pandas as pd
import pytest

from alphaforge.h25_depth_shells import DEPTH_SHELLS
from alphaforge.h25_runner import run_h25_multi_symbol


def _panel(symbol, seed, n=900):
    rng = np.random.default_rng(seed)
    latent = np.zeros(n)
    for index in range(1, n):
        latent[index] = 0.6 * latent[index - 1] + rng.normal(scale=0.5)
    returns = rng.normal(scale=0.0001, size=n)
    returns[1:] += 0.0002 * np.tanh(latent[:-1])
    mid = 100 * np.exp(np.cumsum(returns))
    frame = pd.DataFrame({
        "symbol": symbol,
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


def test_h25_multisymbol_runner_corrects_the_joint_primary_family(tmp_path):
    inputs = []
    for symbol, seed in (("BTCUSDT", 51), ("ETHUSDT", 52)):
        path = tmp_path / f"{symbol}.csv"
        _panel(symbol, seed).to_csv(path, index=False)
        inputs.append(path)

    output = tmp_path / "global"
    report = run_h25_multi_symbol(
        inputs, output, horizons_bars=(1,), n_splits=3,
        min_train_bars=100, n_bootstrap=100, n_permutations=59,
    )

    assert report["status"] == "completed"
    assert report["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert report["symbol_count"] == 2
    assert report["primary_comparison_count"] == 10
    assert report["global_model_summary_count"] == 14
    assert report["primary_inference_scope"].find("every supplied symbol") >= 0
    primary = pd.read_csv(output / "global_primary_comparisons.csv")
    assert set(primary["symbol"]) == {"BTCUSDT", "ETHUSDT"}
    assert len(primary) == 10
    assert (primary["global_by_q_value"] >= primary["global_bh_q_value"]).all()
    saved = json.loads(
        (output / "h25_multisymbol_report.json").read_text()
    )
    assert saved["data_provenance"] == report["data_provenance"]


def test_h25_multisymbol_runner_requires_multiple_panels(tmp_path):
    panel = tmp_path / "one.csv"
    _panel("BTCUSDT", 51).to_csv(panel, index=False)
    with pytest.raises(ValueError, match="at least two"):
        run_h25_multi_symbol([panel], tmp_path / "out")

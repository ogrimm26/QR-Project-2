import numpy as np
import pandas as pd
import pytest

from alphaforge.h24_l2_imbalance import (
    build_l2_imbalance_features,
    run_h24_l2_imbalance_suite,
)


def _synthetic_panel(n=1200, seed=29):
    rng = np.random.default_rng(seed)
    latent_depth = np.zeros(n)
    latent_depth[0] = rng.normal()
    for index in range(1, n):
        latent_depth[index] = (
            0.75 * latent_depth[index - 1] + rng.normal(scale=0.5)
        )
    returns = rng.normal(scale=0.00008, size=n)
    returns[1:] += 0.00004 * np.tanh(latent_depth[:-1])
    mid = 100.0 * np.exp(np.cumsum(returns))
    imbalance = np.tanh(latent_depth)
    panel = pd.DataFrame({
        "symbol": "BTCUSDT",
        "decision_timestamp_ms": 1_800_000_000_000 + np.arange(n) * 1000,
        "bar_seconds": 1,
        "mid_price": mid,
        "book_valid": True,
        "book_age_ms": rng.uniform(10, 250, size=n),
        "spread_bps": rng.uniform(0.5, 3.0, size=n),
        "microprice_basis_points": 0.6 * imbalance + rng.normal(scale=0.1, size=n),
        "depth_imbalance_1": 0.7 * imbalance + rng.normal(scale=0.2, size=n),
        "depth_imbalance_5": imbalance + rng.normal(scale=0.1, size=n),
        "depth_imbalance_10": 0.9 * imbalance + rng.normal(scale=0.15, size=n),
        "depth_imbalance_20": 0.8 * imbalance + rng.normal(scale=0.2, size=n),
        "signed_volume": rng.normal(size=n),
        "non_rpi_signed_volume": 0.2 * imbalance + rng.normal(size=n),
        "unknown_rpi_signed_volume": rng.normal(scale=0.2, size=n),
        "signed_trade_count": rng.normal(size=n),
        "trade_count": rng.poisson(8, size=n),
        "volume": rng.lognormal(mean=1.0, sigma=0.3, size=n),
        "trade_bar_observed": rng.random(n) > 0.05,
    })
    return panel


def test_h24_features_are_prefix_causal():
    panel = _synthetic_panel()
    cutoff = 700
    changed = panel.copy()
    changed.loc[cutoff + 1:, "mid_price"] *= 1.2
    changed.loc[cutoff + 1:, "depth_imbalance_5"] *= -1
    changed.loc[cutoff + 1:, "signed_volume"] *= 10

    original_features = build_l2_imbalance_features(panel)
    changed_features = build_l2_imbalance_features(changed)

    columns = [
        "mid_return_1", "mid_return_5", "mid_return_10",
        "mid_volatility_10", "log_volume", "log_trade_count",
        "depth_imbalance_5", "microprice_basis_points", "spread_bps",
    ]
    pd.testing.assert_frame_equal(
        original_features.loc[:cutoff, columns],
        changed_features.loc[:cutoff, columns],
    )


def test_h24_runs_matched_purged_walk_forward_and_global_inference():
    panel = _synthetic_panel()
    predictions, report = run_h24_l2_imbalance_suite(
        panel,
        horizons_bars=(1, 5, 10),
        n_splits=3,
        min_train_bars=100,
        n_bootstrap=100,
        n_permutations=59,
    )

    assert report["status"] == "completed"
    assert report["hypothesis"] == "H24"
    assert report["result_count"] == 18
    assert report["primary_comparison_count"] == 12
    assert set(predictions["family"]) == {
        "price_quote", "trade_flow",
        "H24_depth_1", "H24_depth_5",
        "H24_depth_10", "H24_depth_20",
    }
    assert predictions.groupby(
        ["horizon_bars", "family"]
    )["timestamp"].nunique().min() > 100

    primary = [
        row for row in report["paired_comparisons_vs_trade_flow"]
        if row["challenger"].startswith("H24_depth_")
    ]
    assert len(primary) == 12
    assert all(0 <= row["p_value"] <= 1 for row in primary)
    assert all(
        row["global_by_q_value"] >= row["global_bh_q_value"]
        for row in primary
    )
    assert report["primary_global_by_significant"] <= report[
        "primary_global_bh_significant"
    ]


def test_h24_invalid_book_gap_removes_overlapping_forward_labels():
    panel = _synthetic_panel()
    gap = 600
    panel.loc[gap, "book_valid"] = False
    panel.loc[gap, "mid_price"] = np.nan
    for column in (
        "depth_imbalance_1", "depth_imbalance_5",
        "depth_imbalance_10", "depth_imbalance_20",
        "microprice_basis_points", "spread_bps", "book_age_ms",
    ):
        panel.loc[gap, column] = np.nan

    predictions, report = run_h24_l2_imbalance_suite(
        panel,
        horizons_bars=(5,),
        depth_bands=(5,),
        n_splits=3,
        min_train_bars=100,
        n_bootstrap=100,
        n_permutations=59,
    )

    assert report["status"] == "completed"
    timestamps = predictions.loc[
        predictions["horizon_bars"] == 5, "timestamp"
    ].to_numpy()
    decision_times = panel["decision_timestamp_ms"].to_numpy()
    gap_time = decision_times[gap]
    assert not np.any((timestamps >= gap_time - 5_000) & (timestamps <= gap_time))


def test_h24_rejects_irregular_time_grid_and_invalid_configuration():
    panel = _synthetic_panel()
    panel.loc[100, "decision_timestamp_ms"] += 1000
    with pytest.raises(ValueError, match="complete regular"):
        build_l2_imbalance_features(panel)

    with pytest.raises(ValueError, match="depth_bands"):
        run_h24_l2_imbalance_suite(
            _synthetic_panel(),
            depth_bands=(3,),
            n_splits=3,
            min_train_bars=100,
            n_bootstrap=100,
            n_permutations=59,
        )

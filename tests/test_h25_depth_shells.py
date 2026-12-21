import numpy as np
import pandas as pd
import pytest

from alphaforge.bybit_orderbook import replay_bybit_orderbook
from alphaforge.h25_depth_shells import (
    DEPTH_SHELLS,
    build_h25_depth_shell_features,
)
from alphaforge.h25_depth_shell_suite import (
    build_h25_alpha_features,
    run_h25_depth_shell_suite,
)


def _deep_snapshot(ts=1000, levels=100):
    bids = [[str(1000 - i), str(i + 1)] for i in range(levels)]
    asks = [[str(1002 + i), str(2 * (i + 1))] for i in range(levels)]
    return {
        "type": "snapshot", "ts": ts, "cts": ts - 1,
        "data": {"s": "BTCUSDT", "b": bids, "a": asks, "u": 100, "seq": 500},
    }


def _research_panel(n=900, seed=81, planted_shell=(11, 50)):
    rng = np.random.default_rng(seed)
    latent = np.zeros(n)
    for index in range(1, n):
        latent[index] = 0.65 * latent[index - 1] + rng.normal(scale=0.6)
    returns = rng.normal(scale=0.00008, size=n)
    if planted_shell is not None:
        returns[1:] += 0.00018 * np.tanh(latent[:-1])
    mid = 100.0 * np.exp(np.cumsum(returns))
    panel = pd.DataFrame({
        "symbol": "BTCUSDT",
        "decision_timestamp_ms": 1_800_000_000_000 + np.arange(n) * 1000,
        "bar_seconds": 1,
        "mid_price": mid,
        "book_valid": True,
        "book_age_ms": rng.uniform(10, 200, size=n),
        "spread_bps": rng.uniform(0.5, 2.5, size=n),
        "microprice_basis_points": rng.normal(scale=0.1, size=n),
        "signed_volume": rng.normal(size=n),
        "non_rpi_signed_volume": rng.normal(size=n),
        "unknown_rpi_signed_volume": rng.normal(scale=0.2, size=n),
        "signed_trade_count": rng.normal(size=n),
        "trade_count": rng.poisson(8, size=n),
        "volume": rng.lognormal(mean=1.0, sigma=0.3, size=n),
    })
    for lower, upper in DEPTH_SHELLS:
        signal = np.tanh(latent) if (lower, upper) == planted_shell else rng.normal(size=n)
        panel[f"depth_shell_{lower}_{upper}_imbalance"] = signal
    return panel


def test_h25_shell_feature_builder_preserves_timestamp_and_shells():
    book, _ = replay_bybit_orderbook([_deep_snapshot()], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert features.loc[0, "decision_timestamp_ms"] == 999
    assert features.loc[0, "symbol"] == "BTCUSDT"
    assert list(DEPTH_SHELLS) == [(1, 1), (2, 5), (6, 10), (11, 50), (51, 100)]
    for lower, upper in DEPTH_SHELLS:
        column = f"depth_shell_{lower}_{upper}_imbalance"
        assert np.isfinite(features.loc[0, column])
        assert -1.0 <= features.loc[0, column] <= 1.0


def test_h25_truncated_shells_remain_missing_not_partial():
    book, _ = replay_bybit_orderbook([_deep_snapshot(levels=20)], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert np.isfinite(features.loc[0, "depth_shell_6_10_imbalance"])
    assert np.isnan(features.loc[0, "depth_shell_11_50_imbalance"])
    assert np.isnan(features.loc[0, "depth_shell_51_100_imbalance"])


def test_h25_invalid_book_rows_are_retained_but_features_are_missing():
    event = _deep_snapshot()
    event["data"]["a"][0][0] = event["data"]["b"][0][0]
    book, _ = replay_bybit_orderbook([event], depth_levels=100, sample_every_ms=1)
    features = build_h25_depth_shell_features(book)
    assert len(features) == 1
    assert not features.loc[0, "book_valid"]
    assert features.filter(like="_imbalance").isna().all().all()


def test_h25_rejects_duplicate_sample_keys_and_missing_columns():
    book, _ = replay_bybit_orderbook(
        [_deep_snapshot(), _deep_snapshot(ts=2000)],
        depth_levels=100, sample_every_ms=1,
    )
    with pytest.raises(ValueError, match="unique"):
        build_h25_depth_shell_features(pd.concat([book, book], ignore_index=True))
    with pytest.raises(ValueError, match="missing columns"):
        build_h25_depth_shell_features(pd.DataFrame({"symbol": ["BTCUSDT"]}))


def test_h25_shell_features_are_prefix_causal():
    events = [_deep_snapshot(ts=1000 + index * 1000) for index in range(8)]
    original_book, _ = replay_bybit_orderbook(
        events, depth_levels=100, sample_every_ms=1
    )
    altered_events = [
        _deep_snapshot(ts=1000 + index * 1000) for index in range(8)
    ]
    for event in altered_events[5:]:
        event["data"]["b"][50][1] = "999999"
        event["data"]["a"][50][1] = "1"
    altered_book, _ = replay_bybit_orderbook(
        altered_events, depth_levels=100, sample_every_ms=1
    )
    original = build_h25_depth_shell_features(original_book)
    altered = build_h25_depth_shell_features(altered_book)
    columns = [column for column in original if "depth_shell_" in column]
    pd.testing.assert_frame_equal(original.loc[:4, columns], altered.loc[:4, columns])


def test_h25_rejects_nonfinite_and_fractional_timestamps():
    book, _ = replay_bybit_orderbook(
        [_deep_snapshot()], depth_levels=100, sample_every_ms=1
    )
    nonfinite = book.copy()
    nonfinite["alignment_timestamp_ms"] = nonfinite["alignment_timestamp_ms"].astype(float)
    nonfinite.loc[0, "alignment_timestamp_ms"] = np.inf
    with pytest.raises(ValueError, match="timestamps must be finite"):
        build_h25_depth_shell_features(nonfinite)

    fractional = book.copy()
    fractional["alignment_timestamp_ms"] = (
        fractional["alignment_timestamp_ms"].astype(float) + 0.5
    )
    with pytest.raises(ValueError, match="integer milliseconds"):
        build_h25_depth_shell_features(fractional)


def test_h25_alpha_feature_builder_is_prefix_causal():
    panel = _research_panel()
    changed = panel.copy()
    cutoff = 500
    changed.loc[cutoff + 1:, "mid_price"] *= 1.2
    changed.loc[cutoff + 1:, "depth_shell_11_50_imbalance"] *= -1
    original = build_h25_alpha_features(panel)
    altered = build_h25_alpha_features(changed)
    columns = [
        "mid_return_1", "mid_return_5", "mid_return_10",
        "mid_volatility_10", "depth_shell_11_50_imbalance",
    ]
    pd.testing.assert_frame_equal(
        original.loc[:cutoff, columns], altered.loc[:cutoff, columns]
    )


def test_h25_planted_shell_signal_recovers_incremental_oos_information():
    predictions, report = run_h25_depth_shell_suite(
        _research_panel(n=900, planted_shell=(11, 50)),
        horizons_bars=(1,),
        n_splits=3,
        min_train_bars=100,
        n_bootstrap=100,
        n_permutations=59,
    )
    assert report["status"] == "completed"
    assert report["hypothesis"] == "H25"
    assert report["result_count"] == 7
    assert report["primary_comparison_count"] == 5
    assert set(predictions["family"]) == {
        "price_quote", "trade_flow",
        "H25_shell_1_1", "H25_shell_2_5", "H25_shell_6_10",
        "H25_shell_11_50", "H25_shell_51_100",
    }
    planted = next(
        row for row in report["results"]
        if row["family"] == "H25_shell_11_50"
    )
    incremental = next(
        row for row in report["paired_comparisons_vs_trade_flow"]
        if row["challenger"] == "H25_shell_11_50"
    )
    assert planted["spearman_ic"] > 0.20
    assert incremental["delta_spearman_ic"] > 0.05
    assert all(
        row["global_by_q_value"] >= row["global_bh_q_value"]
        for row in report["paired_comparisons_vs_trade_flow"]
        if row["challenger"].startswith("H25_shell_")
    )


def test_h25_null_fixture_does_not_produce_large_shell_ic():
    _, report = run_h25_depth_shell_suite(
        _research_panel(n=900, seed=92, planted_shell=None),
        horizons_bars=(1,),
        n_splits=3,
        min_train_bars=100,
        n_bootstrap=100,
        n_permutations=59,
        random_state=7,
    )
    shell_rows = [
        row for row in report["results"]
        if row["family"].startswith("H25_shell_")
    ]
    assert len(shell_rows) == 5
    assert max(abs(row["spearman_ic"]) for row in shell_rows) < 0.20


def test_h25_future_perturbation_cannot_change_first_oos_fold():
    panel = _research_panel(n=900)
    horizon = 1
    n_splits = 3
    test_size = max(1, len(panel) // (n_splits + 2))
    first_test = len(panel) - n_splits * test_size
    first_test_stop = first_test + test_size
    first_perturbation = first_test_stop + horizon
    altered = panel.copy()
    future = altered.index[first_perturbation:]
    altered.loc[future, "mid_price"] *= np.linspace(0.8, 1.2, len(future))
    for lower, upper in DEPTH_SHELLS:
        column = f"depth_shell_{lower}_{upper}_imbalance"
        altered.loc[future, column] *= 3.0
    config = {
        "horizons_bars": (horizon,), "n_splits": n_splits,
        "min_train_bars": 100, "n_bootstrap": 100,
        "n_permutations": 59,
    }
    original, _ = run_h25_depth_shell_suite(panel, **config)
    changed, _ = run_h25_depth_shell_suite(altered, **config)
    columns = [
        "symbol", "family", "horizon_bars", "timestamp",
        "prediction", "target", "fold",
    ]
    left = original.loc[original["fold"] == 1, columns].sort_values(
        ["timestamp", "family"], kind="mergesort"
    ).reset_index(drop=True)
    right = changed.loc[changed["fold"] == 1, columns].sort_values(
        ["timestamp", "family"], kind="mergesort"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_h25_rejects_fractional_decision_timestamps_and_irregular_grids():
    panel = _research_panel(n=100)
    fractional = panel.copy()
    fractional["decision_timestamp_ms"] = (
        fractional["decision_timestamp_ms"].astype(float) + 0.25
    )
    with pytest.raises(ValueError, match="integer milliseconds"):
        run_h25_depth_shell_suite(fractional, horizons_bars=(1,))

    irregular = panel.copy()
    irregular.loc[30, "decision_timestamp_ms"] += 500
    with pytest.raises(ValueError, match="regular bar-end grid"):
        run_h25_depth_shell_suite(irregular, horizons_bars=(1,))

def test_h25_oos_eligibility_does_not_depend_on_future_book_validity():
    panel = _research_panel(n=900)
    n_splits = 3
    test_size = max(1, len(panel) // (n_splits + 2))
    first_test = len(panel) - n_splits * test_size
    decision_index = first_test + 4
    future_index = decision_index + 1
    altered = panel.copy()
    altered.loc[future_index, "book_valid"] = False
    config = {
        "horizons_bars": (1,), "n_splits": n_splits,
        "min_train_bars": 100, "n_bootstrap": 100,
        "n_permutations": 59,
    }
    original_predictions, _ = run_h25_depth_shell_suite(panel, **config)
    altered_predictions, _ = run_h25_depth_shell_suite(altered, **config)
    timestamp = int(panel.loc[decision_index, "decision_timestamp_ms"])
    original_rows = original_predictions.loc[
        original_predictions["timestamp"] == timestamp
    ].sort_values("family").reset_index(drop=True)
    altered_rows = altered_predictions.loc[
        altered_predictions["timestamp"] == timestamp
    ].sort_values("family").reset_index(drop=True)
    assert len(original_rows) == len(DEPTH_SHELLS) + 2
    pd.testing.assert_frame_equal(original_rows, altered_rows)

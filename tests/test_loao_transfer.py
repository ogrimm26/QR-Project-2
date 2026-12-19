import numpy as np
import pandas as pd
import pytest

from alphaforge.loao_transfer import run_leave_one_asset_out_transfer


def _bars(seed: int, drift: float = 0.0, n: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, 0.01, n)
    close = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close * (1.0 + rng.normal(0, 0.001, n)),
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.lognormal(10.0, 0.2, n),
    })


def test_loao_transfer_excludes_held_out_asset_and_respects_label_maturity():
    assets = {"AAA": _bars(1), "BBB": _bars(2, 0.0002), "CCC": _bars(3, -0.0001)}
    predictions, report = run_leave_one_asset_out_transfer(
        assets, horizon=3, n_splits=2, min_train=40, min_test=5,
    )
    assert report["status"] == "completed"
    assert set(predictions["asset"]) == set(assets)
    for row in predictions.itertuples():
        assert row.asset not in row.source_assets
        assert row.source_max_label_end < row.test_start
        assert row.source_observations >= 40
    assert predictions["domain_shift_rms"].notna().all()


def test_loao_does_not_use_held_out_asset_rows_for_training():
    assets = {"AAA": _bars(11), "BBB": _bars(12), "CCC": _bars(13)}
    first, _ = run_leave_one_asset_out_transfer(
        assets, horizon=2, n_splits=2, min_train=40, min_test=5,
    )
    changed = dict(assets)
    changed["AAA"] = _bars(999, drift=0.02)
    second, _ = run_leave_one_asset_out_transfer(
        changed, horizon=2, n_splits=2, min_train=40, min_test=5,
    )
    # AAA is held out, so perturbing AAA cannot change its source-only forecasts.
    left = first.loc[first["asset"] == "AAA", "prediction"].to_numpy()
    right = second.loc[second["asset"] == "AAA", "prediction"].to_numpy()
    assert left == pytest.approx(right)


def test_loao_requires_multiple_assets_and_valid_parameters():
    with pytest.raises(ValueError, match="at least two"):
        run_leave_one_asset_out_transfer({"AAA": _bars(1)})
    with pytest.raises(ValueError, match="invalid"):
        run_leave_one_asset_out_transfer(
            {"AAA": _bars(1), "BBB": _bars(2)}, min_test=1,
        )

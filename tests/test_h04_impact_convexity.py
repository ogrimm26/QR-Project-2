import numpy as np
import pandas as pd

from alphaforge.h04_impact_convexity import (
    build_impact_features,
    run_impact_convexity_experiment,
)


def _trades(n_bars=420, seed=41):
    rng = np.random.default_rng(seed)
    timestamps, prices, sizes, sides = [], [], [], []
    price = 100.0
    start = pd.Timestamp("2026-02-01", tz="UTC")
    for bar in range(n_bars):
        for _ in range(int(rng.poisson(9))):
            side = int(rng.choice([-1, 1]))
            size = float(rng.lognormal(-0.5, 0.4))
            price *= np.exp(0.00002 * side * size + rng.normal(0, 0.0001))
            timestamps.append(start + pd.Timedelta(seconds=bar * 60 + int(rng.integers(0, 59))))
            prices.append(price)
            sizes.append(size)
            sides.append(side)
    return pd.DataFrame({"timestamp": timestamps, "price": prices,
                         "size": sizes, "side": sides})


def test_impact_features_include_quadratic_terms():
    bars = build_impact_features(_trades(100), impact_window=20)
    assert {"signed_ofi_squared", "impact_curvature",
            "signed_impact_curvature"}.issubset(bars.columns)
    assert np.isfinite(bars["signed_ofi_squared"]).all()
    assert bars["impact_curvature"].notna().sum() > 0


def test_h04_walk_forward_pipeline_compares_three_families():
    predictions, report = run_impact_convexity_experiment(
        _trades(), n_splits=3, min_train_bars=40, impact_window=20
    )
    assert report["status"] == "completed"
    assert set(predictions["family"]) == {
        "baseline", "linear_flow", "nonlinear_impact"
    }
    assert all("bh_q_value" in row for row in report["results"])

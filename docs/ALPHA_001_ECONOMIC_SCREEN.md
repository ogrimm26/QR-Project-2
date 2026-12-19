# ALPHA-001 — Economic candidate screen

## Objective

Turn matched out-of-sample forecasts from H21-H23 into an explicit, cost-sensitive
single-asset trading screen. This closes the gap between predictive diagnostics
and executable economics. It does not claim that a signal has been discovered.

## Reproducible run

Prepare a historical Binance Spot aggTrades file using the existing archive
fetcher. For example:

```bash
python scripts/fetch_binance_archive.py \
  --symbol BTC/USDT \
  --start-date 2026-08-01 \
  --end-date 2026-10-31 \
  --output data/raw/btcusdt_aggtrades.parquet

python scripts/run_alpha_screen.py \
  --trades data/raw/btcusdt_aggtrades.parquet \
  --output-dir artifacts/alpha_screen
```

The date range is an example, not a preselected winning period. Repeat the
screen on separately declared chronological periods and additional assets.
Do not use the same period both to select a candidate and to claim final
confirmatory performance.

## Candidate families

The screen consumes H21-H23 out-of-sample forecasts:

- baseline: momentum and realised volatility.
- linear_flow: baseline plus current signed order-flow imbalance.
- H21_tail_conditioned_flow: whether the current flow is extreme relative to
  its strictly prior rolling distribution.
- H22_asymmetric_regime_impact: separate buy/sell pressure and interactions
  with observable high-volatility and flow-tail states.
- H23_lagged_flow_transmission: current and lagged signed flow.

Every family must have the identical OOS timestamp set. A candidate is not
allowed to benefit from a more favourable evaluation sample.

## Economic simulation

The H21-H23 labels are aligned to the execution delay: with delay d and
holding horizon h, a feature observed at close t predicts the return from
close t+d to close t+d+h. The execution simulator then shifts the position by
d bars and scores that same close-to-close interval. This prevents scoring a
forecast against a return that has already elapsed before the position exists.

The screen uses the shared execution simulator with:

- one full bar of execution delay;
- a holding period equal to the forecast horizon, implemented as overlapping
  equally weighted signal cohorts;
- unit long/short positions from the sign of each forecast;
- fee, half-spread, slippage and volume-scaled square-root impact;
- optimistic, base and stressed cost scenarios.

Cost assumptions are deliberately exposed in the output and are not claimed
to be calibrated exchange estimates. The simulator is a single-asset proxy,
not a queue-aware execution model. The current screen does not model market
impact from order-book depth or estimate capacity from a calibrated impact
curve.

The output reports gross/net compounded return, net return relative to the
baseline, drawdown, turnover, total cost drag and per-bar Sharpe. Event-time
bars are irregularly spaced, so the screen does not annualise Sharpe using a
clock-time convention.

## Exploratory screen-pass rule

A family passes the screen only if it has:

1. positive net compounded return in every supplied cost scenario; and
2. higher net compounded return than the baseline in every supplied cost
   scenario.

This is intentionally a screening rule, not a statistical alpha declaration.
It does not correct for the fact that H21-H23 and prior hypotheses were
selected after substantial research iteration. A passing candidate still
requires a frozen search-family manifest, a genuinely untouched holdout,
selection-aware inference, independent replication, and capacity/cost
calibration on the target venue.

## Output files

- `oos_predictions.csv`: timestamped predictions from all model families.
- `research_report.json`: predictive evaluation report from H21-H23.
- `economic_screen.csv`: one row per model family and cost scenario.
- `economic_screen_report.json`: screen configuration and pass/fail summary.

A missing screen-pass family is a valid negative result. Do not loosen the
rule after inspecting results and then present the revised result as if it
were pre-specified.

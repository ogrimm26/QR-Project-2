# ALPHA-003 — Horizon-matched holding-period sensitivity

## Research question

Do H21-H23 order-flow features become more useful when forecasts target a
longer post-execution return interval, and can overlapping holding cohorts
reduce the excessive turnover seen in the one-bar ALPHA-001/002 strategy?

This is a new exploratory experiment. It does not change or overwrite the
one-bar ALPHA-001 and ALPHA-002 results.

## Frozen design

- Assets: BTC/USDT and ETH/USDT.
- Periods: 1–7 August 2026 and 1–7 September 2026.
- Forecast/holding horizons: 5 and 10 event-time bars.
- Execution delay: 1 event-time bar.
- Bar width: 60 seconds.
- Five expanding walk-forward folds, with pre-test purge equal to the forecast
  horizon.
- Same H21-H23 feature families, baseline and linear-flow comparison.
- Same Ridge model, fold-local preprocessing and cost scenarios.
- Same 100,000 quote-currency capital assumption.

The eight matrix cells are all evaluated independently. No thresholds or
parameters are tuned on the test periods.

## Target and execution alignment

For a prediction available at close t, execution delay d=1 and holding
horizon H, the target is:

```
target[t] = log(close[t + 1 + H] / close[t + 1])
```

The execution simulator now represents each forecast as an equally weighted
cohort. A cohort enters after the execution delay and remains active for H
bars. Overlapping cohorts are netted into one portfolio position; total gross
exposure remains bounded by the leverage cap.

This makes the simulated PnL interval match the target interval. It also
reduces turnover mechanically by distributing each signal across its holding
period. The strategy is not a queue-aware execution model and does not model
intrabar fills.

## Evaluation

Report for every asset-period-horizon cell:

- pooled OOS Spearman IC and block-bootstrap interval;
- circular-shift diagnostic and BH-adjusted q-values;
- paired OOS IC difference versus the baseline;
- fold stability and directional accuracy;
- gross and net compounded return;
- turnover, drawdown and cost drag under all three cost scenarios.

A longer horizon is not a win merely because its cumulative gross return is
larger. Compare each model only with its same-cell baseline and report all
cells. Do not pool event-time bars across assets or horizons.

## Decision rule

A candidate remains exploratory unless it shows consistent positive
incremental predictive information and positive net economics across multiple
asset-period cells. A single winning cell or horizon does not justify
promotion. Any future threshold/selection policy must be pre-specified and
evaluated on a final untouched holdout.

## Implementation

- `alphaforge.execution.simulate_execution`: overlapping equal-weight holding
  cohorts and netted portfolio exposure.
- `alphaforge.alpha_screen.screen_oos_candidates`: horizon-aware economic
  screen.
- `scripts/run_alpha_screen.py`: sets the target horizon and matching holding
  period from the same CLI argument.
- `.github/workflows/alpha-horizon-sensitivity.yml`: reproducible eight-cell
  public-data matrix.

# ALPHA-001 — BTC/USDT pilot results

## Decision

**No alpha candidate passed.** The first execution-aligned empirical pilot found no positive directional information from H21-H23 at the tested one-event-bar horizon, and none of the forecast families produced positive net compounded returns under the stated execution-cost scenarios.

This is a useful negative result, not a failed software run. Do not promote any H21-H23 family as an alpha signal from this sample.

## Dataset and configuration

| Item | Value |
|---|---|
| Instrument | Binance Spot BTC/USDT |
| Source | Binance Public Data Spot monthly/daily aggTrades archive |
| Inclusive dates | 1–7 November 2026 UTC |
| Aggregate trade events | 5,723,155 |
| File size | 76,738,446 bytes |
| SHA-256 | `ac8bfef987c64d5db6ed944995d9dce41fc6c1bc9b258d4fde21d6d4e1920f15` |
| Event-time bars | 10,080 one-minute bars |
| OOS observations per family | 7,198 |
| Walk-forward folds | 5 |
| Forecast horizon | 1 event bar |
| Execution delay | 1 event bar |
| Model | Ridge with fold-local median imputation and standardisation |

The target is aligned to the execution interval: a forecast formed at close t predicts the return from close t+1 to close t+2. The simulator shifts the position by one bar and scores that same return interval.

## Predictive results

| Family | Spearman IC | 95% block-bootstrap CI | Shift p | BH q | Directional accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline | -0.0162 | [-0.0422, 0.0092] | 0.136 | 0.340 | 48.36% |
| Linear flow | -0.0168 | [-0.0428, 0.0082] | 0.110 | 0.340 | 48.11% |
| H21 tail-conditioned flow | -0.0095 | [-0.0337, 0.0202] | 0.390 | 0.650 | 48.01% |
| H22 asymmetric regime impact | -0.0067 | [-0.0321, 0.0174] | 0.550 | 0.688 | 47.79% |
| H23 lagged flow transmission | -0.0037 | [-0.0286, 0.0223] | 0.752 | 0.752 | 48.62% |

All absolute IC estimates are negative and all confidence intervals include zero. None of the circular-shift diagnostics is significant after BH adjustment.

H23 has a small positive paired IC difference versus the baseline: +0.0125, with a block-bootstrap interval of [0.00015, 0.02469]. This is a relative comparison against a weak negative baseline, not evidence of positive standalone predictive alpha. H21 and H22 paired intervals include zero.

## Execution results

The sign strategy uses one-bar execution delay, unit long/short exposure and the shared volume-scaled square-root impact proxy. Cost assumptions are illustrative, not calibrated venue estimates.

| Family | Gross return | Optimistic net | Base net | Stressed net | Turnover |
|---|---:|---:|---:|---:|---:|
| Baseline | -10.33% | -55.38% | -77.82% | -94.53% | 1,269 |
| Linear flow | -11.81% | -60.57% | -82.39% | -96.50% | 1,437 |
| H21 | -13.79% | -89.35% | -98.69% | -99.98% | 3,223 |
| H22 | -9.82% | -85.46% | -97.66% | -99.94% | 2,859 |
| H23 | -9.63% | -93.38% | -99.52% | -100.00% | 4,131 |

No candidate has positive net return or beats the baseline under all cost scenarios. H22 and H23 have somewhat less-negative gross returns than the baseline, but their higher turnover overwhelms that difference after costs.

The cost model is stylised and the very large losses should not be read as a calibrated forecast of live trading losses. They show that this naive sign-and-rebalance policy is not viable under the stated assumptions.

## Interpretation

1. The current H21-H23 feature families do not establish positive directional predictability at this horizon.
2. The small H23 paired improvement is insufficient: its absolute IC remains negative, its shift-test p-value is high, and its paired interval is only marginally above zero.
3. The candidate forecasts generate more position changes than the baseline. The resulting turnover makes the current execution policy particularly uneconomic.
4. A longer holding period or a selective-entry policy may reduce turnover, but those are new strategy choices and must be specified before evaluation. The current economic screen intentionally supports only the one-bar target/holding alignment.

## Next research steps

- Replicate on non-overlapping BTC periods and ETH/USDT before drawing any general conclusion.
- Examine whether the signal is horizon- or regime-specific using a separately implemented multi-bar holding-period simulator.
- If testing selective entries or smoothed signals, freeze the policy grid and choose parameters using training/validation data only; retain an untouched final period.
- Recalibrate spread, fees, slippage and impact to the actual venue and order type before interpreting net economics.
- Keep the null result in the experiment registry. Do not relax the screen-pass rule after seeing this sample.

## Reproducibility

- Workflow run: [50523790927](https://github.com/ogrimm26/QR-Project-2/actions/runs/50523790927)
- Workflow artifact: [alpha-001-btcusdt-screen](https://github.com/ogrimm26/QR-Project-2/actions/runs/50523790927/artifacts/17324426071)
- Dataset fingerprint: `ac8bfef987c64d5db6ed944995d9dce41fc6c1bc9b258d4fde21d6d4e1920f15`

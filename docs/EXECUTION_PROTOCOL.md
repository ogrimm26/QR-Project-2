# Execution and transaction-cost protocol

## Purpose

Every predictive experiment can emit timestamped out-of-sample predictions. This module converts those predictions into a single-asset position stream and measures gross and net close-to-close performance under a common set of assumptions.

## Timing convention

A prediction timestamp is the close at which the forecast becomes available. The default execution delay is one full bar. The position at timestamp t is formed from the prediction at t-1, then earns the close-to-close return from t to t+1. The final price row is excluded because its subsequent return is unknown.

Predictions and price bars must have unique, matching timestamps. The simulator does not silently interpolate missing prices or forward-fill predictions.

## Position construction

- Sign mode: fixed long/short exposure outside a neutral prediction threshold.
- Linear mode: use prediction magnitude as exposure, clipped to a maximum leverage.
- Turnover is the absolute change in exposure, including initial entry from cash.

## Cost model

Per-unit-turnover costs are additive:
- fee bps,
- half-spread bps,
- slippage bps,
- square-root impact bps = impact coefficient × sqrt(participation).

Participation is traded notional divided by bar notional. Traded notional uses capital × absolute change in exposure; bar notional uses base-asset volume × close. If base volume is unavailable, impact is disabled and explicitly reported. This is a stylised cost model, not a calibrated market-impact law.

## Reported metrics

Gross return, net compounded return, annualised Sharpe, maximum drawdown, mean/total turnover, mean cost per unit turnover, cumulative cost drag, average exposure, fraction of time invested and participation.

## Limitations

This is a single-asset bar-level simulator. It does not model queue priority, partial fills, latency distributions, order types, intrabar path, borrow/funding, market closures, corporate actions, market impact feedback or capacity beyond the participation proxy. Cost parameters must be calibrated to venue, instrument, size and period. Do not interpret backtest results as executable PnL without those extensions.

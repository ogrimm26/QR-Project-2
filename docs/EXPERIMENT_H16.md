# H16 — Intraday seasonal liquidity shocks

## Research question

Do activity and price-response surprises relative to the same UTC time-of-day in prior sessions add information beyond ordinary momentum, volatility and raw flow?

## Mechanism and features

Continuous markets exhibit strong intraday variation in trading activity and liquidity. A raw volume or event-count increase may be entirely predictable from the clock. H16 compares:
- a clock-time and momentum/volatility baseline;
- raw OFI and activity surprises;
- robust seasonal deviations in event count, volume, absolute return and absolute OFI, plus their interactions.

For each time slot, the seasonal reference is computed from prior observations at that same UTC slot. The current observation is excluded from the reference using a one-observation lag. Robust z-scores use the rolling median and median absolute deviation. Empty clock intervals are retained with zero activity and forward-filled last price. The builder rejects event-time gaps above six hours by default so a missing archive chunk is not silently converted into a long run of zero activity; the threshold is configurable and should be tightened for more liquid instruments.

## Falsifiable tests

1. Does seasonality-adjusted activity improve OOS rank IC versus the clock-time baseline?
2. Is the incremental IC difference positive under paired moving-block bootstrap on matched timestamps?
3. Does the effect survive alternative bar widths, lookback lengths, UTC offset choices, assets and subperiods?
4. Does the signal remain after execution delay and calibrated spread, fee, slippage and impact costs?

## Data and limitations

Requires timestamped trades with aggressor side. The implementation assumes a continuous 24/7 market and UTC clock. Equity markets need exchange calendars, opening/closing auctions, holidays and daylight-saving treatment. Same-slot history can be sparse; report the effective seasonal sample count. The feature is a predictive hypothesis, not a claim that the seasonal baseline is stable.

## Research grounding

- Angerer, Gramlich & Hanke (2025), *Order Book Liquidity on Crypto Exchanges*, Journal of Risk and Financial Management 18(3), 124. https://doi.org/10.3390/jrfm18030124. The paper studies intraday liquidity variation across crypto exchanges and motivates controlling for predictable clock-time structure.
- Mota Navarro, Leyvraz & Larralde (2025), *Empirical properties of volume dynamics in the limit order book*, Physica A 130234. https://doi.org/10.1016/j.physa.2024.130234. Their results emphasise that order-volume dynamics can be time-scale dependent.

These papers motivate the control design; neither establishes H16.

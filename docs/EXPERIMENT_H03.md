# H03 — State-conditioned event clustering

## Research question

Do bursts of aggressive trading activity contain more information about subsequent returns when the market appears resilient to contemporaneous price impact?

The falsifiable prediction is an interaction: event intensity alone should be less informative than event intensity conditioned on a resilience state. A positive result would require the interaction model to improve genuinely out-of-sample rank information and remain stable across assets, periods, event definitions and cost assumptions.

## Measurement

The H03 pipeline builds regular clock-time bars from timestamped trade prints, retaining zero-trade intervals between the first and last observed event.

- **Event intensity:** an exponentially decaying filter of bar-level trade counts. This is a Hawkes-style excitation score with a fixed decay parameter, not a maximum-likelihood-fitted Hawkes process and not an estimate of structural branching ratio.
- **Resilience proxy:** trailing median absolute return per unit volume, inverted relative to current absolute return per volume. Larger values mean the current bar moved less per unit volume than its recent reference. It is a trade-based price-impact proxy, not quoted depth, queue replenishment or order-book resilience.
- **Interaction:** log-scaled event-intensity surprise multiplied by log-scaled resilience proxy.

The model compares a momentum/volatility baseline, event intensity augmentation, and the state-interaction family. Ridge preprocessing is fitted independently inside each expanding walk-forward fold. Forward labels are purged with a horizon-sized embargo.

## Falsification and reporting

The experiment reports pooled out-of-sample Spearman IC, directional accuracy, circular-shift p-values and Benjamini-Hochberg q-values across the three model families. Circular shifts preserve each series' serial ordering but rely on approximate stationarity; this is a diagnostic, not a universal null.

Do not interpret a higher in-sample fit or a single positive fold as evidence. Before any trading interpretation, add:
- independent symbols and time periods;
- event definitions based on volume and signed flow, not only raw counts;
- sensitivity to decay time and bar width;
- block-bootstrap confidence intervals and regime-stratified results;
- spread, fees, slippage, latency and capacity assumptions.

## Data limitations

The current public Binance aggTrades archive supplies aggregated executions and aggressor-side inference. It does not expose the full order book or individual order lifecycle. Therefore H03 is currently a trade-event proxy study. A genuine liquidity-resilience test requires synchronized order-book updates or market-by-order data.

## Status

Executable research prototype. No empirical conclusion is claimed until real data is supplied and the experiment is run.

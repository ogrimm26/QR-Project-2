# Data-gated hypotheses: H05, H08 and H13

These hypotheses are intentionally implemented as schema-strict feature builders, not promoted to trade-print experiments.

- **H05 fragmentation-conditioned lead-lag** requires synchronised mid-prices from at least two venues. Venue dispersion and lagged cross-venue return interactions are computed only when both venues are observed.
- **H08 entropy-conditional imbalance** requires actual displayed bid/ask depth plus trade-sign entropy. Queue imbalance and entropy interactions are computed directly; OHLCV is not accepted as a substitute.
- **H13 liquidity replenishment** requires consistent displayed depth and aggressive-flow observations. The replenishment proxy is depth change following signed aggressive flow; sampling cadence and depth distance must be held consistent.

Before forecasting, each builder needs a label-aligned walk-forward harness, venue timestamp synchronisation checks, stale-quote filters, survivorship controls, and execution-aware costs. H05/H08/H13 remain data-gated until suitable order-book or multi-venue data is available.


## H18 — classified message traffic

H18 requires provider-classified participant groups and message-level event semantics. The feature builder maps aggressive and add events to side-signed pressure and cancellations to the opposite sign, then standardises each participant class against lagged history. This is a feature prototype only. A full experiment needs future quoted/effective spread or realised impact labels, venue-specific event validation, feed-latency controls and a clear participant-class provenance statement.

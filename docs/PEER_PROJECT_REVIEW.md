# Peer-project review: what ALPHAFORGE should adopt

Reviewed 19 December 2026. Public repository results are treated as claims to
inspect, not as independently reproduced evidence. We borrow research designs
and engineering patterns, not code wholesale.

## Closest comparable research systems

| Project | Distinctive approach | What we should adapt | What we should not assume |
|---|---|---|---|
| [MicroAlpha Research Lab](https://github.com/RouzAY/microalpha-research) | Separates execution benchmarks, real-data alpha evaluation and cross-market transfer; uses a domain-shift gate and fallback. | Separate prediction alpha from execution quality; test transfer to held-out assets/venues; report degradation and fallback behavior. | Its headline performance is project-reported and not independently reproduced here. |
| [crypto-microstructure](https://github.com/MarcoSalzer/crypto-microstructure) | Large feature-combination corpus, null-importance screening, clustering and explicit fee-aware strategy tests. | Test whether feature states are reproducible under rolling/block resampling and can be assigned using past data only; separate oracle cluster labels from deployable labels. | A large feature library or attractive ex-post clusters do not imply a recoverable or tradable signal. Its own results document unstable partitions and cost failures. |
| [Microstructure-Lab](https://github.com/MrRobotop/microstructure-lab) | Deterministic event simulation, price-time-priority matching, execution policies, fill metrics and run manifests. | Add reproducible run artifacts and execution metrics where data supports them; use deterministic simulation for unit tests only. | Synthetic matching results are not empirical market evidence. A full C++ engine is not currently necessary for ALPHAFORGE. |
| [Quant Infra](https://github.com/punksapien/quant-infra) | Modular research, microstructure analytics, backtesting and operational execution boundaries. | Preserve downward-only architecture boundaries and explicit research/evidence interfaces. | Live exchange connectivity is outside the current research scope. |
| [Hyperliquid Paper Trading Lab](https://github.com/GagziW/hyperliquid-paper-trading-lab) | Same-event paper/backtest comparisons, frozen simulation settings, explicit parameter search accounting and negative findings. | Freeze evaluation/cost configs; record search attempts; compare replay and paper runs only on overlapping observed events. | One-day paper results and bar-generated book assumptions cannot prove fill realism. |
| [Crypto Liquidity Loop](https://github.com/scottsr00/crypto-liquidity-loop) | Immutable run configuration, predeclared train/validation/test periods, cross-asset and macro filters, missing-data fail-closed behavior. | Add macro/market conditioning with release-time-aware data; hash inputs and fail closed on missing or stale features. | Current revised macro histories are not automatically point-in-time histories. |
| [market-microstructure-alpha-research](https://github.com/kiranvirat76/market-microstructure-alpha-research) | Compact pipeline from LOB features through IC, quintiles, decay, costs, capacity and attribution. | Standardise signal decay, quantile spreads, capacity and attribution reports. | Challenge datasets and short samples are not broad-market validation. |
| [quant-research-ofi](https://github.com/kethanse66-cyber/quant-research-ofi) | Cross-asset OFI with regime detection and transaction-cost evaluation; README highlights the gap between predictive signal and tradability. | Make gross predictive value and net executable value separate report sections. | Repository claims should be reproduced against our own data and costs. |

## Design changes selected for ALPHAFORGE

### A. Regime robustness is a first-class result

The new alphaforge.robustness.regime_stability_report accepts timestamped OOS
predictions and precomputed regime labels, then reports overall and
regime-conditional IC, directional accuracy, MAE, target dispersion and,
when supplied, net-return observations and mean net bps. The companion
quantile_spread_report sorts OOS forecasts into score buckets and reports the
realised target spread between the top and bottom buckets.

The function deliberately does not infer regimes. The regime labels must be
constructed from information available at the prediction time. Small groups
remain visible as insufficient_sample instead of disappearing from reports.

### B. Separate four questions

1. **Predictability:** does the feature forecast a future target OOS?
2. **Recoverability:** can a state/cluster be assigned from past data alone?
3. **Executability:** does the signal survive spread, fees, delay, slippage and fill constraints?
4. **Transferability:** does it survive new assets, venues and regimes?

Do not collapse these into one score.

### C. Improve the standard report contract

For each registered experiment, work toward:
- horizon-by-horizon IC and signal decay;
- quantile/portfolio spread and turnover;
- regime-conditional results and sample counts;
- gross and net bps after explicitly configured costs;
- execution assumptions, participation and capacity sensitivity;
- asset/venue transfer results;
- confidence intervals and search-family correction;
- frozen config, data fingerprint, commit and artifacts.

### D. Preserve negative evidence

The peer projects with the most useful research lessons report failed parameter
grids, unstable clusters, fee barriers and failed transfer. ALPHAFORGE should
treat these as durable scientific outputs. A null or negative result should be
registered and visible, not discarded.

## Prioritised roadmap

1. **Implemented in this PR:** regime-conditional OOS reporting, forecast quantile spreads, a Streamlit upload/workbench, CSV export and append-only ledger registration.
2. **Implemented next:** a shared multi-horizon evaluator now reports horizon decay, fold stability and paired incremental rank IC against a baseline, with one BH correction across the selected horizon × model × feature-family search family. Next, extend the same contract to native outputs from H01/H03/H04/H07 and the daily risk/macro experiments.
3. **Then:** add cross-asset/venue transfer with a training-only domain-shift score and a conservative baseline fallback.
4. **Then:** build event-level execution replay with explicit fill assumptions, partial fills, delay, adverse selection and participation.
5. **Later:** build feature-state stability diagnostics and event-interval-aware CPCV. Keep these separate from the final chronological holdout.

### E. Cross-hypothesis suite evaluation

The shared `summarize_research_suite_predictions` evaluator now accepts frozen
OOS predictions from multiple experiments, horizons and feature families. It
scores each experiment independently, computes paired incremental IC against
that experiment's baseline on matched timestamps, and applies BH correction
across the complete experiment × horizon × family search set within each
sampling unit. Clock-time and event-time bars are separate correction families.

The Streamlit trade-mechanism workbench now runs H01, H03, H04 and H07 on one
uploaded trade dataset and presents a shared summary and paired comparisons.
This is not a pooled ranking: H03 uses a complete clock-time grid, while H01,
H04 and H07 use event-time bars. Their target construction and mechanism
definitions remain distinct. The suite is an inference and presentation
standard, not a claim that the hypotheses are economically interchangeable.

## Data and scope constraints

- Daily OHLCV cannot validate queue dynamics, order-book replenishment or
  message-level participant pressure.
- Trade/aggTrade data supports aggressor-flow and trade-price proxies, not
  displayed depth or passive order changes.
- Synthetic order books are for controlled software tests, not empirical alpha.
- Macro and cross-asset features require point-in-time availability, timezone
  alignment and stale/missing-data rules.
- Public-repository headline metrics are not copied into ALPHAFORGE's result
  ledger; only our own reproducible runs can become project evidence.

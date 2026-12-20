# ALPHAFORGE scientific audit — 19 December 2026

This audit records what the current code actually measures, what has been strengthened, and what is still needed before any empirical claim can be promoted. An implemented hypothesis is not a validated result.

## 1. Data and measurement boundaries

| Data tier | Available input | Claims it can support | Claims it cannot support |
|---|---|---|---|
| Daily OHLCV | Daily open/high/low/close/volume | Coarse price-impact, range and volume proxies; cross-asset risk tests | Quoted spread, queue depth, cancellations, replenishment, intraday execution |
| Trades / aggTrades | Timestamp, price, size, aggressor side | Trade-sign entropy, signed executed flow, event counts, trade-price response proxies | Full order-message dynamics, displayed liquidity, passive order pressure, participant identity |
| Order book | Snapshots or updates with price-level depth | Queue imbalance, spread, depth change and replenishment, subject to feed quality | Hidden liquidity or true participant intent without additional data |
| Multi-venue | Synchronized venue-level quotes/trades | Venue dispersion and lead-lag, subject to clock and symbol alignment | Universal price-discovery leadership from one pair or one period |
| Classified order messages | Aggressive/add/cancel events plus provider-supplied participant class | Participant-class pressure and message-traffic surprise | HFT classification inferred solely from event frequency |

The public Binance aggTrades archive is an execution archive, not a full market-by-order feed. A Bybit historical L2 archive adapter now streams snapshot/delta JSONL, verifies ZIP CRC, records SHA-256 provenance, replays update IDs and fails closed on gaps until the next snapshot. It provides visible price-level depth only; the standard feed excludes RPI and contains no individual order IDs or participant labels. Bybit L2 must not be merged with Binance trades as if they were the same venue. A same-venue Bybit linear/inverse trade adapter is now available. It preserves the CSV archive timestamp in microseconds, taker side and optional RPI field; a backward-only panel builder aligns it to L2 samples with an explicit tolerance. This is measurement plumbing, not an empirical result. Every real study should record source, symbol mapping, timestamp unit, aggressor convention, filters, missing intervals, venue and data checksum.

## 2. What the existing mechanisms mean

- **H01 / H09:** recovery is inferred from trade-price displacement after aggressor-flow shocks. It is not quote-depth recovery, and unresolved half-life observations are censored rather than known recovery times.
- **H02:** entropy is two-category trade-sign Shannon entropy by bar, based on trade counts. It is not entropy rate of the full event sequence. Its value must be tested beyond OFI and price baselines.
- **H03:** event intensity is an exponentially decayed trade-count filter. It is Hawkes-style, not a fitted Hawkes process. The resilience measure is a trade-price impact proxy.
- **H04:** the quadratic coefficient is a rolling reduced-form association between absolute trade-bar OFI and absolute return. It is not structural Kyle lambda or order-book impact.
- **H06:** Amihud and range are daily proxies; the target is future realised volatility. Directional hit rate is not an appropriate metric for this risk target.
- **H07:** the response profile is a rolling lagged covariance/variance estimator from trade-bar flow innovations and returns. It is not a fully estimated structural propagator.
- **H10:** the eight states are transparent online threshold partitions, not latent HMM regimes.
- **H11:** finite-grammar symbolic discovery now selects expressions on nested purged inner folds and compares them with a linear baseline. It remains exploratory and needs a final untouched holdout and search-family correction.
- **H12:** the transfer experiment now compares target-only, all-source pooling and nearest-donor pooling. Donor distances use training-only daily OHLCV fingerprints; source forward labels are purged before target test start. This is not learned order-book microstructure transfer.
- **H14:** disagreement scale is estimated on a chronological calibration tail inside each training fold, separated from calibration fitting by a label-horizon purge. Two-model disagreement remains a heuristic, not calibrated epistemic uncertainty.
- **H15:** mechanism names refer to feature groups. Equal weighting does not establish independent mechanisms or conditional diversification.
- **H16:** same-UTC-slot activity baselines use only earlier sessions, with median/MAD scaling. The implementation assumes continuous 24/7 markets.
- **H17:** common liquidity stress is a leave-one-target-out cross-sectional factor built from trailing-standardised daily Amihud proxies. It is a low-frequency risk proxy, not a direct book measure.
- **H18:** message pressure is a schema-strict feature builder only. It requires actual participant-classified order messages and is not forecast-tested. It supports aggressive/add/cancel/update events, but not all provider-specific message semantics.
- **H19:** world currency order-flow factors require synchronised international currency-flow data. The current implementation is a feature builder, not a return-prediction experiment.

## 3. Statistical controls now shared across experiments

For H01-H04, H06-H07, H09-H12, H14-H17 the experiment summaries use:
- chronological expanding outer folds with a pre-test label purge;
- fold-isolated imputation, scaling and model fitting;
- pooled OOS Spearman IC, MAE/RMSE and fold-level IC dispersion;
- moving-block bootstrap intervals for rank IC;
- circular-shift diagnostics with an approximate-stationarity caveat;
- BH adjustment across comparisons in the returned experiment family;
- paired moving-block bootstrap differences in IC versus a named baseline, matched on timestamps and realised targets.

The bootstrap preserves missing positions rather than compressing the time axis. Block length remains a sensitivity choice and should be stress-tested. The paired IC interval is more relevant to an incremental-feature claim than comparing two independent IC intervals.

## 4. Remaining statistical weaknesses

1. **Researcher degrees of freedom:** the ledger's BH view includes only registered runs. It cannot correct unregistered experiments, undocumented parameter searches, discarded datasets or manual iteration. Every attempted variant must be registered before looking at results.
2. **No universal family definition yet:** BH within a single experiment is not programme-wide control. Define families prospectively (hypothesis × universe × horizon × model/search family) and use a stronger procedure such as Hansen SPA or a Reality Check where appropriate.
3. **Circular-shift assumptions:** the null is a stationarity diagnostic. Regime changes, seasonality, overlapping labels and structural breaks can invalidate its interpretation.
4. **Final holdout:** most current experiments repeatedly use expanding walk-forward folds. Reserve a final untouched period for the complete frozen research specification.
5. **Block length:** report sensitivity over multiple block lengths and consider stationary bootstrap or HAC alternatives. No single block length is universally correct.
6. **Regime and cross-sectional dependence:** asset-level bootstrap is not enough for a panel. Use date-clustered or two-way resampling where appropriate.
7. **Calibration and economics:** prediction intervals and IC do not establish strategy profitability. All strategy claims need execution delay, spread, fees, slippage, market impact, capacity, funding/borrow and venue-specific constraints.
8. **Multiplicity of horizons:** overlapping forward returns induce serial dependence and cross-horizon dependence. Purging one horizon does not automatically validate a large multi-horizon search.

## 5. Priority empirical sequence

1. Obtain a reproducible multi-week or multi-month Bybit L2 archive plus same-venue trades for several liquid instruments; record checksums, update continuity, clock fields and exact schemas.
2. Freeze a small H02/H03/H04/H07/H16 research family, run all variants, and register every attempt.
3. Compare baseline and augmented forecasts with paired block intervals and fold/regime stability.
4. Export only OOS predictions into the common execution simulator; calibrate cost assumptions to the venue and size.
5. Run H17 on a synchronized multi-asset daily panel as a separate risk-forecasting study.
6. Do not promote H05/H08/H13/H18 beyond data-gated status until genuine book/message data is available.

## 6. Literature that motivates current directions

- Angerer, Gramlich & Hanke (2025), *Order Book Liquidity on Crypto Exchanges*. https://doi.org/10.3390/jrfm18030124
- Mota Navarro, Leyvraz & Larralde (2025), *Empirical properties of volume dynamics in the limit order book*. https://doi.org/10.1016/j.physa.2024.130234
- Liu, Bao, Han & Li (2025), *Liquidity commonality in cryptocurrencies*. https://doi.org/10.1016/j.frl.2025.108187
- Abad, Massot, Nawn, Pascual & Yagüe (2025), *Message traffic and short-term illiquidity in high-speed markets*. https://doi.org/10.1016/j.ememar.2024.101251
- Dai, Shi & Zhang (2026), *Estimating market liquidity from daily data: Marrying microstructure models and machine learning*. https://doi.org/10.1016/j.finmar.2025.101019
- Anastasopoulos et al. (2026), *Order flow and cryptocurrency returns*. https://doi.org/10.1016/j.finmar.2026.101047
- Muhle-Karbe, Ouazzani Chahdi, Rosenbaum & Szymanski (2026), *A unified theory of order flow, market impact, and volatility*. https://arxiv.org/abs/2601.23172

The references motivate testable mechanisms and measurement choices. They are not evidence that ALPHAFORGE has discovered profitable signals.


## H20 — Macro-financial incremental information

H20 compares a market-only Ridge model (lagged returns and realised volatility)
with a macro-augmented Ridge model on identical expanding-window test dates.
The macro features are built from ALFRED vintages with a strict
realtime_start < decision_date rule. This is intentionally conservative because
vintage dates do not reveal intraday release times. The experiment uses fold-
local imputation/scaling and an embargo equal to the forward horizon. It now
reports prespecified conditional partitions for volatility, policy-rate
changes, annual inflation level and credit spreads; each threshold is estimated
inside the training fold and applied unchanged to its test fold. These are
observable proxies, not latent Markov states or identified structural shocks.
H20 also reports paired absolute-error improvements within each state using
Newey-West/HAC uncertainty with at least five lags, and applies a global
Benjamini-Hochberg adjustment across conditional state-level loss tests. This
is not a full Giacomini-White conditional predictive-ability test. It is a
prototype: daily market returns may be too noisy for macro predictors, the
current model is not a recession classifier, and a final untouched holdout,
regime stability, and economic-cost evaluation remain outstanding.

Research context: yield-curve forecasting evidence is time-varying and
sensitive to specification (Haubrich, 2021,
https://doi.org/10.1146/annurev-financial-100620-065648). Federal Reserve
out-of-sample comparisons find that combining term spreads with credit-risk
measures can outperform univariate spread models for recession probability
(Pike & Vazquez-Grande, 2019,
https://doi.org/10.17016/2380-7172.2454). These findings motivate testing
incremental information; they do not imply that the same predictors forecast
short-horizon equity or crypto returns.


## 7. Trial-level preregistration and multiplicity ledger

The SQLite ledger now has a separate immutable trial registry. Each exact
configuration is registered with a hypothesis ID, prospective family ID,
rationale, primary endpoint and direction before execution. A SHA-256
configuration identity is frozen. Lifecycle events (started, failed,
abandoned, excluded and run registered) are appended to a separate
append-only event table; failed and abandoned variants remain visible.

A result can be linked to a trial only when its configuration hash matches,
the trial registration timestamp precedes the run-registration timestamp, and
the latest trial event is `started`. The dashboard retains unmatched legacy
runs but labels them `exploratory_unregistered`; they are not attributed to a
preregistered family. The start event is an auditable user assertion, not a
cryptographic proof that computation began at that instant.

The ledger reports both global BH adjustment across all recorded p-values and
family-specific BH adjustment using the preregistered family IDs. Legacy
results are grouped under `legacy-unregistered`. A family ID entered into the
trial registry is not, by itself, proof that the family search space was
closed before outcomes were observed. Confirmatory claims still require the
separate immutable family manifest in `research_registry.py`, with its full
universe, sample, feature/model variants, split, endpoint, null tests, cost
scenarios and promotion criteria. Neither ledger correction captures
unregistered experiments that never enter the system.


## 7. H21–H23 flow-tail and regime-transmission suite

H21–H23 add a shared trade-only ablation family. H21 uses the prior-only rolling 90th percentile of absolute trade-bar OFI to flag unusual executed-flow magnitude. H22 separates positive and negative OFI and interacts each side with causal volatility and flow-tail states. H23 adds one-to-three-bar lagged OFI terms and a tail-state interaction. All features are indexed at bar close; the tail threshold and state thresholds are shifted to exclude the current observation from their reference distributions.

The suite uses the same expanding folds, forward target, horizon embargo, fold-local Ridge preprocessing, named price-only and linear-flow baselines, pooled OOS metrics, block-bootstrap intervals, circular-shift diagnostics, BH adjustment within the returned run, and paired moving-block IC comparisons. Tests cover prefix causality and invariance of past features to future price changes.

Important limits:
- The flow-tail state is not an estimate of latent liquidity-demand tails.
- The volatility state is not a quote-depth or queue regime.
- Buy/sell asymmetry is predictive reduced-form evidence, not a structural impact estimate.
- Lagged OFI is not a fitted Hawkes process or structural propagator.
- The BH family is limited to model families in the current run; all horizons, bar widths and other trials still require pre-registration and programme-level accounting.
- The Bybit L2 and same-venue trade readers, causal panel builder and H24 prototype are now implemented, but no empirical H21–H24 or H05/H08/H13 claim follows from data availability alone; use a frozen multi-symbol sample and untouched later holdout.

See [H21–H23 protocol](EXPERIMENT_H21_H23.md) and [research basis](H21_H23_RESEARCH_BASIS.md).

## 5. Dependence-aware multiplicity sensitivity

The ALPHA-002/003, ALPHA-004 and ALPHA-005 artifact aggregators now report
both global Benjamini–Hochberg (BH) and Benjamini–Yekutieli (BY) q-values.
BH is more powerful but requires independence or suitable positive dependence
among valid p-values. BY is conservative and controls FDR under arbitrary
dependence, assuming the individual p-values are valid. In the completed
grids reviewed on 20 December 2026, no result survives BH; the minimum BY
q-value is 1.000 in each grid. This does not validate the circular-shift
null, correct for unregistered research, or replace an untouched holdout.


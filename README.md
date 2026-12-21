# ALPHAFORGE — QR Project 2

**A research laboratory for information-driven, nonlinear market alpha.**

ALPHAFORGE studies whether interactions between order-flow information, liquidity resilience, volatility state and event clustering contain predictive information beyond conventional price and volume signals. It also provides a common walk-forward evaluation, experiment-governance and execution-cost framework.

**Research status:** an evolving exploratory research system, not a claim that any signal is profitable. Implemented features and experiments must not be confused with validated empirical findings. Synthetic data is for software validation only.

## Research thesis

Raw returns may contain little directional information while the market's *response to events* is more structured. The project treats the market as a dynamical system: shocks arrive, liquidity absorbs or amplifies them, and the speed and asymmetry of the response may reveal information.

The research programme spans trade-sign entropy, order-flow imbalance, price-impact response, event clustering, liquidity stress, cross-asset information, symbolic feature discovery, transfer learning, forecast uncertainty and macro-financial context.

## Start the research workstation

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,data]"
python scripts/fetch_binance_archive.py --symbol BTC/USDT --start-date 2026-11-01 --end-date 2026-11-02
python scripts/fetch_bybit_orderbook.py --symbol BTCUSDT --market linear --start-date 2026-11-01 --end-date 2026-11-02 --depth auto
python scripts/fetch_bybit_trades.py --symbol BTCUSDT --market linear --start-date 2026-11-01 --end-date 2026-11-02
pytest
streamlit run app.py
```

The archive-fetch command is an example for downloading a short sample. Check the selected date range and available archive coverage before running a larger study. Open the local URL printed by Streamlit, normally http://localhost:8501.

## Research suite

The current executable suite covers H01–H04, H06–H07, H09–H12, H14–H17, H20 and H21–H25. H24 tests cumulative L2 imbalance; H25 tests five disjoint price-weighted depth shells against matched same-venue trade-flow and quote baselines. Historical Bybit L2 and same-venue linear/inverse trade ingestion are available, together with single-day and continuous multi-day panel builders; see [the Bybit L2 data guide](docs/BYBIT_L2_DATA.md). H25 includes single-panel and multi-symbol runners; the latter applies joint BH/BY corrections across all supplied symbol × shell × horizon comparisons. H24 and H25 have synthetic-tested harnesses, but neither has an established real-archive result. H05/H08/H13 remain unvalidated. The ALPHA-002/003 suite-wide inference audit applies one BH correction across all asset-period-horizon cells, not only within individual runs; see [the global inference audit](docs/ALPHA_002_003_GLOBAL_INFERENCE.md). H05, H08, H13, H18 and H19 are data-gated or feature-only and must not be described as completed return-prediction experiments.

| Study | Research question / measurement |
|---|---|
| H01 | Liquidity-recovery asymmetry after trade-flow shocks; recovery is inferred from trade-price displacement, not quote-depth recovery. |
| H02 | Trade-sign entropy and entropy innovations, including interactions with signed order-flow imbalance, beyond momentum and flow baselines. |
| H03 | Event intensity conditioned on a trade-based liquidity-resilience proxy; the intensity filter is Hawkes-style, not a fitted Hawkes process. |
| H04 | Nonlinear price-impact association using a rolling quadratic specification; not structural Kyle lambda. |
| H06 | Volatility forecasting from daily liquidity proxies such as Amihud and range measures. |
| H07 | A lagged flow-to-return response profile estimated from trade-bar flow innovations and returns. |
| H09 | Shock-magnitude-normalised recovery half-life and subsequent reversal. |
| H10 | Online market-state transition features using transparent threshold partitions, not a latent HMM. |
| H11 | Symbolic feature discovery under a finite grammar and complexity budget, with nested purged inner-fold selection. |
| H12 | Cross-asset transfer using training-only daily OHLCV fingerprints; compares target-only, pooled and nearest-donor approaches. |
| H14 | Forecast disagreement as a potential decision variable; disagreement is a heuristic, not calibrated epistemic uncertainty. |
| H15 | Conditional combination of feature groups; equal weighting does not prove independent mechanisms. |
| H16 | Intraday activity and price-response surprises relative to prior same-UTC-time-of-day sessions. |
| H17 | Common cross-asset liquidity stress using daily Amihud proxies; a low-frequency risk proxy, not a direct order-book measure. |
| H20 | Incremental macro-financial information from point-in-time ALFRED features versus a market-only baseline on identical walk-forward dates. |
| H24 | Incremental information in cumulative same-venue L2 depth imbalance beyond lagged quotes and executed trade flow. |
| H25 | Incremental information in five disjoint price-weighted L2 depth shells beyond lagged quotes and same-venue trade flow. |

The full hypothesis catalogue and data requirements are described in the individual experiment protocols and the [scientific audit](docs/SCIENTIFIC_AUDIT.md). The new [H21–H23 flow-regime suite](docs/EXPERIMENT_H21_H23.md) tests tail-conditioned flow, buy/sell asymmetry and lagged transmission; its [research basis](docs/H21_H23_RESEARCH_BASIS.md) records the literature and open-source adaptations.

### Data-gated hypotheses

- **H05:** cross-venue lead–lag requires synchronised multi-venue data.
- **H08:** entropy-conditional order-flow imbalance requires suitable order-book or trade-flow inputs beyond the current baseline feed.
- **H13:** liquidity replenishment requires order-book updates or snapshots.
- **H18:** participant-class message pressure requires genuine provider-classified add, cancel, update and aggressive-order messages.
- **H19:** international currency order-flow factors require synchronised global currency-flow data, not spot FX returns alone.

Daily OHLCV can support coarse price, range and volume proxies. Trade and aggregate-trade data support aggressor-side execution features, but do not reveal full order-message dynamics, displayed depth, queue position or participant identity. See the [scientific audit](docs/SCIENTIFIC_AUDIT.md) for the measurement boundary of every implemented mechanism.

## First empirical study: H02 trade-sign entropy

H02 compares momentum, order-flow imbalance, trade-sign entropy and entropy-conditioned flow interactions. It uses fold-isolated Ridge and histogram gradient-boosting models, expanding walk-forward folds, circular-shift null diagnostics and Benjamini–Hochberg adjustment across the returned model family.

The preferred research input is the Binance monthly Spot aggTrades archive. A recent CCXT fetcher is retained for quick smoke tests, not as the preferred historical inference source. The loader handles the Spot archive's timestamp-unit change from milliseconds to microseconds beginning in January 2025.

The H02 dashboard includes paired comparisons and moving-block bootstrap interval sensitivity. The full out-of-sample timestamp axis is retained even when a forward label is not yet observable; reports distinguish finite prediction/target pairs from the original timestamp-axis length. Block lengths are constrained to be at least the forward-label horizon, and inference is refused when the timestamp axis is shorter than that horizon. This does not guarantee that a chosen block captures all dependence.

See the [H02 experiment protocol](docs/EXPERIMENT_H02.md).

## Evaluation standards

The shared research protocol emphasises:

- Point-in-time feature construction and explicit timestamp conventions.
- Forward labels with explicit horizons, chronological walk-forward splits and pre-test label purging/embargo.
- Fold-local imputation, scaling and model fitting.
- Zero, momentum, reversal, volatility-scaled and linear baselines where appropriate.
- Pooled out-of-sample rank IC, MAE/RMSE, fold-level stability and moving-block bootstrap intervals.
- Paired OOS comparisons against named baselines on matched timestamps and realised targets.
- Circular-shift falsification diagnostics, with stationarity and wraparound caveats.
- Benjamini–Hochberg adjustment within reported experiment families.
- Registration of positive, null, failed and abandoned research variants.

These controls reduce specific forms of leakage and selection bias; they do not eliminate researcher degrees of freedom. The experiment ledger can only adjust tests that have actually been recorded. Confirmatory interpretation requires a frozen family manifest, a final untouched holdout and a disclosed search space. See [research trial registry](docs/RESEARCH_TRIAL_REGISTRY.md), [confirmatory registry workflow](docs/RESEARCH_REGISTRY.md) and [experiment artifact format](docs/EXPERIMENT_ARTIFACTS.md).

Selection-aware diagnostics are available in `alphaforge.selection_bias`: PSR, DSR, CSCV/PBO and White's Reality Check. They complement, rather than replace, chronological walk-forward evaluation and a final untouched holdout. See the [open-source research benchmark and integration decisions](docs/OPEN_SOURCE_RESEARCH_BENCHMARK.md).

## Shared execution and transaction-cost simulator

Experiments can export timestamped out-of-sample predictions to a common execution layer. The simulator supports configurable execution delay, sign or linear exposure, fees, half-spread, slippage and a square-root participation-impact proxy. It reports gross/net returns, Sharpe, drawdown, turnover, exposure and cost drag.

The default convention applies a one-bar execution delay: a prediction available at close (t) informs the position for the next bar, which then earns the subsequent close-to-close return. Missing prices and unmatched timestamps are not silently interpolated or forward-filled.

The cost model is stylised, not a calibrated market-impact law. It is a single-asset position simulator, not a full portfolio, order-book queue or exchange matching-engine simulation. See the [execution protocol](docs/EXECUTION_PROTOCOL.md).

## Macro-financial research: H20

H20 compares a market-only Ridge model with a macro-augmented Ridge model on identical expanding-window OOS timestamps. Macro inputs are built from FRED/ALFRED vintages with a conservative strict prior-day availability rule because vintage dates do not provide intraday release times.

Conditional diagnostics use training-fold thresholds for volatility, policy-rate changes, inflation and credit-spread states. The experiment reports paired state-conditional absolute-error improvements with HAC uncertainty and a global BH adjustment across the conditional loss tests. These are observable partitions, not latent Markov states or identified structural shocks. The current prototype is not a recession classifier and is not a full Giacomini–White conditional predictive-ability test.

See [macro feature construction](docs/MACRO_FEATURES.md) and the [H20 experiment protocol](docs/MACRO_EXPERIMENT.md).

## Public data adapters

The project includes convenience adapters for:

- **FRED / ALFRED:** current observations and historical vintages, including revision history for point-in-time feature construction.
- **Yahoo Finance:** daily and supported intraday OHLCV for equities, ETFs, indices, FX and crypto tickers.

Set `FRED_API_KEY` for FRED/ALFRED requests. Adapter outputs include request metadata, retrieval time, row counts and a SHA-256 fingerprint. A fingerprint identifies the returned dataset; it does not guarantee that a provider will reproduce the same response later.

See [public-data documentation](docs/PUBLIC_DATA.md) and [macro feature construction](docs/MACRO_FEATURES.md).

## Experiment ledger and reproducibility

The Streamlit workstation includes a local append-only SQLite experiment ledger and a separate trial registry. The ledger records configuration identity, run ID, timestamp, metrics, optional Git commit, notes and data fingerprints where available. Repeated configurations do not overwrite earlier runs. Export the JSON ledger regularly: the default SQLite database is local application state, not a remote database or automatic backup.

The trial registry preserves pre-registered variants and lifecycle events, including failed, abandoned and excluded attempts. A result is linked to a trial only when the exact configuration hash matches and the required registration/start ordering is satisfied. Legacy runs remain visible but are labelled exploratory and unregistered.

The ledger provides global and family-level BH views over recorded p-values. It cannot account for experiments that were never registered, and the existence of a family ID does not prove that the complete search space was frozen before outcomes were observed. Confirmatory family manifests provide a stronger contract, but still depend on complete and honest registration.

The [experiment artifact format](docs/EXPERIMENT_ARTIFACTS.md) preserves code/data provenance, OOS predictions and metrics in hash-verifiable run directories.

## Data provenance and measurement limits

- Historical trade-event downloads use the official [Binance Public Data archive](https://github.com/binance/binance-public-data). The current trade archive input is aggTrades, not full market-by-order data.
- Spot timestamps are milliseconds before 2025 and microseconds from January 2025; the loader normalises both to UTC.
- The recent CCXT fetcher is intended for smoke tests, not historical point-in-time inference.
- Daily OHLCV does not support claims about quoted spreads, queue depth, cancellations, replenishment or intraday execution.
- Trade/aggTrade data do not reveal passive displayed liquidity, full order-message dynamics or participant identity.
- Yahoo Finance and public macro feeds are research-grade convenience sources, not licensed point-in-time security-master or exchange-grade tick data.
- Provider terms, survivorship, delistings, symbol mapping, missing intervals, calendars, time zones and corporate actions must be checked for each study.

## Research references

The literature motivates mechanisms and measurement choices; it does not validate ALPHAFORGE's hypotheses or results.

- Briola, Bartolucci & Aste (2025), *Deep limit order book forecasting: a microstructural guide*, Quantitative Finance. https://doi.org/10.1080/14697688.2025.2522911
- Xiao et al. (2025), *LiT: Limit Order Book Transformer*, Frontiers in AI. https://doi.org/10.3389/frai.2025.1616485
- Dai, Shi & Zhang (2026), *Estimating market liquidity from daily data: Marrying microstructure models and machine learning*, Journal of Financial Markets. https://doi.org/10.1016/j.finmar.2025.101019
- Pindza (2026), *Microstructure alpha: hierarchical learning and cross-asset transfer in cryptocurrency markets*, Frontiers in Blockchain. https://doi.org/10.3389/fbloc.2026.1811716
- Xu et al. (2026), *Ascertaining price formation in financial markets with machine learning: Evidence from Chinese stocks*, Pacific-Basin Finance Journal. https://doi.org/10.1016/j.pacfin.2025.103029
- Nikolopoulos (2026), *Spurious Predictability in Financial Machine Learning*, arXiv:2604.15531. https://arxiv.org/abs/2604.15531

For further literature and the methodological limitations of each mechanism, see the individual experiment protocols and [scientific audit](docs/SCIENTIFIC_AUDIT.md).


## Peer methodology review

See [the peer-project review](docs/PEER_PROJECT_REVIEW.md) for research designs adapted from public projects, and the limits on interpreting their results.


## Economic candidate screening

Predictive information is not automatically tradable alpha. ALPHA-001 runs H21-H23 out-of-sample forecasts through the shared execution simulator under optimistic, base and stressed cost assumptions. It requires identical timestamps across candidate families and reports gross/net returns, baseline-relative performance, drawdown, turnover and cost drag.

The first execution-aligned BTC/USDT pilot found no passing candidate. See [ALPHA-001 pilot results](docs/ALPHA_001_PILOT_RESULTS.md).

The ALPHA-002 replication across BTC/USDT and ETH/USDT in August and September found no robust candidate; see [replication protocol](docs/ALPHA_002_REPLICATION_PROTOCOL.md) and [replication results](docs/ALPHA_002_REPLICATION_RESULTS.md).

ALPHA-003 tests five- and ten-bar horizons with matching overlapping holding cohorts. Ten-bar cohorts reduce turnover but do not produce positive net returns. See the [horizon protocol](docs/ALPHA_003_HORIZON_PROTOCOL.md) and [horizon results](docs/ALPHA_003_HORIZON_RESULTS.md).


ALPHA-004 isolates H22 buy/sell, volatility and tail interactions with fold-level coefficient diagnostics. The results do not establish a robust mechanism. Its cell-level BH values are not a global correction across the eight-cell grid; use the [global inference audit](docs/ALPHA_004_GLOBAL_INFERENCE.md), [global results](docs/ALPHA_004_GLOBAL_INFERENCE_RESULTS.md), and aggregator. See the [H22 ablation protocol](docs/ALPHA_004_H22_MECHANISM_PROTOCOL.md) and [results](docs/ALPHA_004_H22_MECHANISM_RESULTS.md).


ALPHA-005 evaluates the existing H02 trade-sign entropy programme with execution-aligned targets, matched economic screens against momentum and flow, and a global 96-test BH correction. No candidate passed; see the [H02 economic protocol](docs/ALPHA_005_H02_ECONOMIC_PROTOCOL.md) and [results](docs/ALPHA_005_H02_ECONOMIC_RESULTS.md).

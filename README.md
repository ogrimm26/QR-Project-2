# ALPHAFORGE — QR-Project-2

**A research laboratory for information-driven, nonlinear market alpha.**

ALPHAFORGE investigates whether the *interaction* between order-flow information, liquidity resilience, volatility state and event clustering contains predictive information beyond conventional price/volume signals.

This is a research system, not a claim that any signal is profitable. All experiments must survive point-in-time feature construction, walk-forward evaluation, the [shared execution and transaction-cost simulator](docs/EXECUTION_PROTOCOL.md), multiple-testing controls and regime/stability analysis.

## Research thesis

A market can exhibit little directional information in raw returns while its *response to events* is predictable. We study the market as a dynamical system: shocks arrive, liquidity absorbs or amplifies them, and the speed/asymmetry of recovery may reveal latent information.

### Initial hypothesis suite

| ID | Hypothesis | Core measurement |
|---|---|---|
| H01 | Liquidity recovery asymmetry predicts short-horizon returns after shocks. | Time-to-recover after downside vs upside order-flow shocks |
| H02 | Trade-sign entropy changes contain information beyond signed volume. | Rolling Shannon entropy and entropy innovations |
| H03 | Event clustering predicts continuation only in resilient-liquidity states. | Hawkes-style event intensity × liquidity state |
| H04 | Price impact convexity forecasts subsequent reversal/continuation. | Nonlinear impact curve from signed flow and volatility |
| H05 | Cross-venue lead-lag strengthens when liquidity fragments. | Venue-specific returns/flow and fragmentation proxy |
| H06 | Volatility-of-liquidity predicts future realised volatility and returns. | Variance of spread/depth/volume proxies |
| H07 | A market's response kernel has a predictive term structure. | Distributed-lag response to signed-flow innovations |
| H08 | Entropy-conditional order-flow imbalance is more useful than unconditional imbalance. | OFI × entropy regime interaction |
| H09 | Extreme-event recovery speed predicts medium-horizon reversal. | Shock magnitude-normalised recovery half-life |
| H10 | Market-state transitions create temporary alpha discontinuities. | Online change-point / state transition features |
| H11 | Symbolic interactions discovered under a complexity budget generalise better than unconstrained search. | Quality-diversity expression search |
| H12 | Transfer from assets with similar daily OHLCV fingerprints improves target forecasts over indiscriminate pooling. | Training-only fingerprint distance; pooled versus nearest-donor transfer |
| H13 | Liquidity replenishment after aggressive flow predicts execution-adjusted returns. | Replenishment rate conditional on signed flow |
| H14 | Forecast uncertainty is itself informative about when a signal should be traded. | Ensemble disagreement / calibrated predictive dispersion |
| H15 | Combining weak, conditionally independent mechanisms improves net alpha more robustly than selecting the strongest standalone signal. | Conditional ensemble and redundancy penalty |
| H16 | Activity and price-response surprises relative to prior same-time-of-day norms add information. | Intraday seasonal robust z-scores |
| H17 | Common cross-asset liquidity stress forecasts target-asset risk. | Cross-sectional commonality, stress breadth and dispersion |
| H18 | Unexpected participant-class message pressure forecasts illiquidity. | Aggressive/add/cancel/update message pressure surprise |
| H19 | Common international currency order flow predicts crypto cross-sectional returns. | World-flow factor, breadth and dispersion |

These are falsifiable research questions, not presumed findings. H05 requires multi-venue data; H08/H13 require order-book data; H18 requires participant-classified order messages; H19 requires synchronised international currency order flow. They remain explicitly data-gated.

See the [scientific audit](docs/SCIENTIFIC_AUDIT.md) for a measurement-by-measurement review of what the suite does and does not establish.

## Research standards

- Features are computed using information available at the decision timestamp only.
- Labels are forward returns with explicit horizons and overlap-aware purging/embargo.
- Walk-forward splits; no random train/test split for time series.
- Baselines include zero, momentum, reversal, volatility-scaled and linear models.
- Report IC, rank IC, calibration, turnover, gross/net returns, drawdown and capacity proxies.
- Correct for multiple testing; retain a complete experiment ledger, including failed trials.
- Synthetic data is for unit tests and pipeline validation only. Never present it as empirical evidence.
- Every result records data source, universe, timestamp convention, costs, code version and parameters.

## First empirical experiment: H02

The first executable study compares momentum, order-flow imbalance, trade-sign entropy, and entropy-conditioned flow interactions. It uses fold-isolated Ridge and histogram gradient boosting models, expanding walk-forward folds, circular-shift null diagnostics, and Benjamini-Hochberg adjustment across the model family. The preferred research input is the Binance monthly Spot aggTrades archive; a recent CCXT fetcher is retained for quick smoke tests. The archive loader accounts for the Spot timestamp change to microseconds from 2025-01 onward.

Protocols: [H01](docs/EXPERIMENT_H01.md), [H02](docs/EXPERIMENT_H02.md), [H03](docs/EXPERIMENT_H03.md), [H04](docs/EXPERIMENT_H04.md), [H06](docs/EXPERIMENT_H06.md), [H07](docs/EXPERIMENT_H07.md), [H09](docs/EXPERIMENT_H09.md), [H10](docs/EXPERIMENT_H10.md), [H11](docs/EXPERIMENT_H11.md), [H12](docs/EXPERIMENT_H12.md), [H14](docs/EXPERIMENT_H14.md), [H15](docs/EXPERIMENT_H15.md), [H16](docs/EXPERIMENT_H16.md), [H17](docs/EXPERIMENT_H17.md), [H18](docs/EXPERIMENT_H18.md), [H19](docs/EXPERIMENT_H19.md), and the [H05/H08/H13 data-gated specifications](docs/DATA_GATED_HYPOTHESES.md). H03 tests event intensity conditioned on a trade-based resilience proxy; H04 compares linear OFI with a trailing quadratic impact specification; H07 estimates the lagged flow-to-return response profile; H10 tests whether transitions between online market states add information beyond state levels.

## Additional research directions

H16 controls for intraday periodicity before calling activity unusual. H17 tests cross-asset liquidity commonality using daily Amihud proxies and is explicitly a risk-forecasting exercise. H18 builds participant-class message-pressure features but does not run a forecast without the required classified order-message feed. H19 builds global currency-flow features but requires international currency order-flow data, not spot FX returns. Recent literature motivating these designs is linked in the individual protocols.

## Shared execution layer

All experiments can export timestamped OOS predictions for the common execution laboratory. The simulator applies configurable execution delay, sign or linear exposure, fees, half-spread, slippage and a square-root participation impact proxy. It reports gross/net returns, Sharpe, drawdown, turnover, exposure and cost drag. See [execution protocol](docs/EXECUTION_PROTOCOL.md).

## Initial implementation

The current executable research suite includes H01-H04, H06-H07, H09-H12, H14-H17; H05/H08/H13/H18/H19 remain data-gated or feature-only as described in their protocols. Daily OHLCV can validate lower-frequency hypotheses; order-book claims require message-level data and must not be inferred from OHLCV.

## Data provenance

Historical trade-event downloads use the official [Binance Public Data archive](https://github.com/binance/binance-public-data), which publishes daily and monthly files. We use daily chunks to keep memory use manageable. Spot timestamps are milliseconds before 2025 and microseconds from 2025-01 onward; the loader normalises both to UTC datetimes. The current loader uses aggTrades (aggregated executions), not full order-by-order market-by-order data.

## Research references

- Briola, Bartolucci & Aste (2025), **Deep limit order book forecasting: a microstructural guide**, *Quantitative Finance*. https://doi.org/10.1080/14697688.2025.2522911
- Xiao et al. (2025), **LiT: Limit Order Book Transformer**, Frontiers in AI. https://doi.org/10.3389/frai.2025.1616485
- Dai, Shi & Zhang (2026), **Estimating market liquidity from daily data: Marrying microstructure models and machine learning**, Journal of Financial Markets 79. https://doi.org/10.1016/j.finmar.2025.101019
- Pindza (2026), **Microstructure alpha: hierarchical learning and cross-asset transfer in cryptocurrency markets**, Frontiers in Blockchain. https://doi.org/10.3389/fbloc.2026.1811716
- Xu et al. (2026), **Ascertaining price formation in financial markets with machine learning: Evidence from Chinese stocks**, *Pacific-Basin Finance Journal*. https://doi.org/10.1016/j.pacfin.2025.103029
- Nikolopoulos (2026), **Spurious Predictability in Financial Machine Learning**, arXiv:2604.15531. https://arxiv.org/abs/2604.15531

The literature motivates the questions and evaluation design; it does not validate ALPHAFORGE's hypotheses. In particular, impressive forecast metrics are not equivalent to executable net alpha.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,data]"
python scripts/fetch_binance_archive.py --symbol BTC/USDT --start-date 2026-11-01 --end-date 2026-11-02
pytest
streamlit run app.py
```


## Research workstation and reproducibility

The Streamlit workstation provides hypothesis discovery, experiment panels, an execution-cost laboratory and a local append-only SQLite ledger. H02 reports pooled walk-forward rank IC with a paired moving-block bootstrap interval. The dashboard's family-wide Benjamini–Hochberg view is recomputed over p-values in registered runs; it is only as complete as the set of runs actually registered. Register negative and null results as well as positive-looking ones.

The ledger stores a canonical configuration hash, separate run ID, timestamp, result metrics, optional Git commit, notes and data fingerprints where the dashboard has them. Repeated configurations do not overwrite earlier runs. Export the JSON ledger regularly: the default SQLite file is local application state, not a remote database or automatic backup.

Moving-block bootstrap intervals preserve short-range dependence within sampled blocks. H02 retains the full OOS test timestamp axis, including rows whose forward labels are not yet observable, so missing labels are not silently compressed before resampling. Reports distinguish the number of finite prediction/target pairs from the original timestamp-axis length. The dashboard exposes an IC interval sensitivity grid over several block lengths, constrained to be at least as long as the forward-label horizon; inference is refused when the available axis is shorter than that horizon. This lower bound does not guarantee adequate dependence capture: inspect interval stability, event clustering and sampling frequency. Block bootstrap does not solve non-stationarity, selection bias or multiple testing. A confidence interval that excludes zero is not, by itself, evidence of executable alpha.


## Free public-data ingestion

ALPHAFORGE now includes direct FRED/ALFRED and Yahoo Finance adapters. See [public-data documentation](docs/PUBLIC_DATA.md) for usage, point-in-time caveats and provenance fields.

- FRED/ALFRED: set the free `FRED_API_KEY` environment variable; request current observations or a historical vintage.
- Yahoo Finance: download daily or supported intraday OHLCV for equities, ETFs, indices, FX and crypto tickers.
- Every fetch returns a tidy dataframe and metadata containing request parameters, retrieval time, row counts and a SHA-256 fingerprint.
- Open the **Public data workbench** in the Streamlit dashboard to fetch, chart and export datasets with their provenance sidecars.

These are research-grade convenience sources, not a substitute for licensed point-in-time security master data, exchange-grade ticks or survivorship-bias-free historical universes. See the documentation for release-time, corporate-action and licensing cautions.


## Macro-financial research (H20)

The point-in-time macro engine and H20 experiment compare a macro-augmented forecast with a market-only baseline on identical expanding-window OOS timestamps. Conditional diagnostics partition held-out predictions by training-fold volatility, policy-rate-change, inflation-level and credit-spread states, with fold-specific thresholds recorded for audit. The dashboard also reports paired state-conditional MAE improvements with HAC uncertainty and a global FDR adjustment. The macro panel resolves ALFRED revisions before calculating features; same-day releases are withheld when intraday publication times are unavailable. See [macro feature construction](docs/MACRO_FEATURES.md) and the [H20 experiment protocol](docs/MACRO_EXPERIMENT.md). Research motivation includes the mixed and regime-dependent evidence on yield-curve predictors and the importance of strict out-of-sample evaluation ([Haubrich, 2021](https://doi.org/10.1146/annurev-financial-100620-065648); [Pike & Vazquez-Grande, 2019](https://doi.org/10.17016/2380-7172.2454)).


## Open-source methodology adaptation

A comparative review of public quant research repositories and an ALPHAFORGE-specific adoption plan is available in [OPEN_SOURCE_METHODOLOGY_ADAPTATION.md](docs/OPEN_SOURCE_METHODOLOGY_ADAPTATION.md). It prioritises selection-aware evidence, registered experiment families, rebuildable run artifacts, panel-safe inference and staged execution realism.


## Confirmatory research registration

ALPHAFORGE now includes an immutable family-manifest contract for confirmatory research. See [the registry workflow](docs/RESEARCH_REGISTRY.md) and [example manifest](docs/templates/confirmatory_manifest.example.json). Exploratory runs remain distinct from confirmatory ledger entries.

The [experiment artifact format](docs/EXPERIMENT_ARTIFACTS.md) preserves code/data provenance, OOS predictions and metrics in a hash-verifiable run directory.


### Research trial governance

ALPHAFORGE now includes an append-only trial registry for exact variant
pre-registration and lifecycle tracking. The dashboard distinguishes linked
pre-registered runs from historical exploratory/unregistered runs and reports
global and family-level BH adjustments. See
[Research Trial Registry](docs/RESEARCH_TRIAL_REGISTRY.md) and the
[Scientific Audit](docs/SCIENTIFIC_AUDIT.md) for the remaining limitations.

Selection-aware Sharpe inference is documented in [SELECTION_BIAS_DIAGNOSTICS.md](docs/SELECTION_BIAS_DIAGNOSTICS.md); the current implementation includes PSR/DSR, with SPA/Reality Check still on the research backlog.

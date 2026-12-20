# ALPHAFORGE experiment catalogue

This catalogue distinguishes executable prototypes from feature-only data-gated work. A prototype is an implementation milestone, not an empirical finding.

| ID | Research question | Current implementation | Data / status |
|---|---|---|---|
| H01 | Asymmetric recovery after downside/upside liquidity shocks | Trade-price recovery asymmetry features and walk-forward comparison | Trades; proxy only, order-book validation needed |
| H02 | Trade-sign entropy innovation | Entropy, OFI and interaction model comparison | Trades; prototype |
| H03 | Event clustering conditional on resilience | Hawkes-style decayed event intensity × trade-impact resilience proxy | Trades; prototype |
| H04 | Nonlinear impact convexity | Trailing quadratic impact coefficient and OOS comparison | Trades; prototype |
| H05 | Fragmentation-conditioned venue lead-lag | Synchronised multi-venue dispersion and lagged return feature builder | Multi-venue; data-gated |
| H06 | Liquidity volatility forecasts future risk | Daily Amihud-proxy volatility vs price/range baseline | Daily OHLCV; prototype |
| H07 | Response-kernel term structure | Rolling distributed-lag OFI innovation response coefficients | Trades; prototype |
| H08 | Entropy-conditioned order-flow imbalance | Queue imbalance × trade-sign entropy feature builder | Order book + trade entropy; data-gated |
| H09 | Shock recovery half-life predicts reversal | Observed trade-price half-recovery crossing proxy and OOS comparison | Trades; proxy only, order-book validation needed |
| H10 | State transitions create alpha discontinuities | Online eight-state classifier and transition-surprise ablation | Trades; prototype |
| H11 | Complexity-constrained symbolic discovery | Finite interpretable expression grammar, complexity-penalised fold-local selection | Daily OHLCV; exploratory prototype |
| H12 | Similarity-conditioned cross-asset transfer | Target-only vs pooled and nearest-donor training using fold-local daily OHLCV fingerprints | Multi-asset daily bars; proxy-based transfer prototype |
| H13 | Liquidity replenishment after aggressive flow | Opposite-side depth-change / replenishment feature builder | Order book + aggressive flow; data-gated |
| H14 | Forecast disagreement helps timing | Ridge / gradient-boosting ensemble disagreement and confidence weighting | Daily OHLCV; prototype |
| H15 | Mechanism-diverse ensembles improve robustness | Separate trend, range-risk and liquidity models with equal-weight aggregation | Daily OHLCV; prototype |
| H16 | Intraday seasonal liquidity shocks | Prior-session same-UTC-slot robust surprises in event count, volume, OFI and absolute returns | Trades; executable prototype |
| H17 | Cross-asset liquidity commonality | Cross-sectional median stress, breadth and dispersion of trailing-standardised daily Amihud proxies | Multi-asset daily OHLCV; executable prototype |
| H18 | Unexpected message-traffic pressure | Participant-class signed pressure from aggressive/add/cancel/update messages, standardised causally | Classified order messages; feature-only data gate |
| H19 | World currency order-flow transmission | Lagged-standardised global currency flow, breadth and dispersion merged into crypto panel | International currency order flow; feature-only data gate |
| H20 | Macro-financial incremental information | Point-in-time ALFRED macro features versus market-only baseline with conditional diagnostics | ALFRED + daily market data; prototype |
| H21 | Flow-tail-conditioned information | Prior-only 90th-percentile absolute-OFI state and tail-conditioned flow ablation | Trades / aggTrades; prototype |
| H22 | Asymmetric regime-dependent flow impact | Separate buy/sell flow and interactions with causal volatility and flow-tail states | Trades / aggTrades; prototype |
| H23 | Lagged flow transmission | Current and three lagged OFI terms, with flow-tail interaction | Trades / aggTrades; prototype |

## Shared evaluation contract

- Chronological expanding folds; no random split.
- Forward labels purged by the forecast horizon.
- Preprocessing and model fitting isolated to each training fold.
- Synthetic data is used only for unit tests.
- All features must be available at the stated decision timestamp.
- Multiple-testing adjustment and serial-dependence-aware null diagnostics are required before making discovery claims.
- A forecast result is not a trading result. Turnover, spread, fees, market impact, capacity and latency must be modelled separately.

## Common inference contract

The trade-based experiments H01-H04, H07, H09-H10, H16 and H21-H23, the L2 experiment H24, and daily experiments H06, H12, H14 and H15, use a shared OOS summary: pooled Spearman IC, moving-block confidence interval, circular-shift diagnostic, fold-level IC dispersion, error metrics and BH adjustment within the returned comparison set. They also report paired moving-block IC differences versus a named baseline on matched timestamps. For H06, directional accuracy is deliberately omitted because its target is volatility, not signed returns. This is stronger than comparing independent confidence intervals, but it is not a substitute for nested model selection or a programme-wide registry of every trial.

## Explicit remaining research gaps

1. Integrate a common execution simulator and cost model across experiments.
2. Add nested model/feature selection and a global experiment registry to account for researcher degrees of freedom across the full registered hypothesis programme.
3. Add block-bootstrap confidence intervals and stability analysis by asset, period and regime.
4. Use the new Bybit L2 archive for visible-depth/spread/replenishment measurements in H01/H03/H09; the trade-derived proxies remain separate and should not be relabelled as order-book impact.
5. Build label-aligned forecasting/evaluation harnesses for H05/H08/H13 on the same-venue Bybit trade/L2 panel; ingestion and causal joins are implemented, but empirical tests are not. Run H24 on frozen real-data panels across symbols and dates before making any claim.
6. Upgrade H11's finite grammar to a nested evolutionary / quality-diversity search, with strict search-budget accounting.
7. Upgrade H12 from daily OHLCV pooling to learned, training-only microstructure representations and leave-one-asset-out tests.
8. Calibrate H14 disagreement using a larger ensemble and proper predictive scoring rules.
9. Test H15's mechanism redundancy and conditional weights only inside training folds.

The suite is considered structurally implemented when every hypothesis has either an executable experiment or an explicit, schema-validated data gate. It is not considered empirically validated until the above gaps are addressed and real datasets are evaluated.

## H21–H23 suite

See [the H21–H23 experiment protocol](EXPERIMENT_H21_H23.md) and [research basis](H21_H23_RESEARCH_BASIS.md). The suite shares a timestamped-trade input, causal feature construction, common expanding folds, matched OOS timestamps, paired block-bootstrap comparisons and explicit trade-only measurement limits. H21–H23 are prototypes, not empirical findings.

## H24 — displayed-depth incremental information

See [the H24 L2 protocol](EXPERIMENT_H24_L2.md). H24 compares price-only and same-venue trade-flow baselines with four displayed-depth imbalance bands over 1/5/10-bar mid-price returns. It uses a complete regular bar-end panel, purged expanding folds, matched paired OOS comparisons and a global BH/BY correction across the 12 depth-band × horizon tests per symbol. H24 is a synthetic-tested prototype; no real-data result is reported.

## Dependence-aware multiplicity

The common inference layer exposes both BH and BY adjusted p-values. BH
assumes independence or suitable positive dependence among valid tests; BY
controls FDR under arbitrary dependence but is more conservative. Neither
procedure compensates for unregistered variants, invalid marginal p-values,
or a research family defined after results have been inspected.

# H21–H23 — Flow-tail information and regime-dependent transmission

## Purpose

This family asks a narrower question than whether order flow predicts returns:

**When does executed order flow carry information, how asymmetric is its price response, and how persistent is that information?**

The family uses one shared timestamped-trade input, one bar construction, one target definition, and identical expanding walk-forward folds. It is an ablation family, not three unrelated searches.

## Hypotheses

| ID | Falsifiable statement | Primary comparison | Required input | Status |
|---|---|---|---|---|
| H21 | Signed flow has different incremental predictive content when its magnitude is extreme relative to the prior flow distribution. | Tail-conditioned flow vs linear-flow and price-only baselines | Trades / aggTrades | Executable prototype |
| H22 | Buy- and sell-initiated flow have different return associations, and these vary with a causal volatility state and flow-tail state. | Buy/sell and state interactions vs linear-flow baseline | Trades / aggTrades | Executable prototype |
| H23 | Lagged signed flow adds predictive information beyond contemporaneous flow, with the lag structure conditioned on current flow-tail state. | Lagged-flow transmission vs current-flow baseline | Trades / aggTrades | Executable prototype |

These are predictive hypotheses. The coefficients are not structural price-impact parameters and do not identify informed trading, passive liquidity, or queue dynamics.

## Measurement and feature timing

Trades are aggregated into non-empty fixed-width event-time buckets using the existing trade-bar convention. Empty clock intervals are not inserted. Buyer-initiated and seller-initiated signs follow the input schema (+1 and -1).

The flow-tail threshold at bar t is the 90th percentile of absolute OFI over the preceding state_window bars, shifted so bar t is excluded from its own reference distribution. Flow extremeness is current absolute OFI divided by that threshold. A zero or unavailable threshold produces a missing ratio, not an infinite value.

The volatility-state threshold compares current trailing realised volatility with the median of its own prior rolling history. Both states are observable at the bar close. The lagged-flow family uses only OFI values at t−1, t−2 and t−3.

For an execution delay d and forecast horizon h, the target at bar t is the
close-to-close log return from bar t+d to bar t+d+h:

```
target[t] = log(close[t + d + h] / close[t + d])
```

The default economic screen uses d=1 and h=1. The execution simulator supports
matching multi-bar holding periods: each forecast opens an equally weighted
cohort held for h bars, with overlapping cohorts netted into one portfolio
position. ALPHA-001 and ALPHA-002 remain frozen at h=1; longer-horizon results
belong to the separately declared ALPHA-003 study.

## Evaluation contract

- One shared set of expanding chronological folds for every feature family.
- Pre-test training-label purge/embargo of at least h event bars.
- Fold-local imputation and scaling through the existing Ridge pipeline.
- Price-only baseline, linear-flow baseline, and three hypothesis-specific challengers.
- Pooled OOS Spearman IC, moving-block confidence intervals, circular-shift diagnostic, fold stability, MAE/RMSE and BH-adjusted q-values.
- Paired moving-block IC differences versus both the price-only baseline and the linear-flow baseline on matched timestamps and realised targets. The latter is the direct incremental test for H21–H23.
- Run the same frozen configuration across multiple forecast horizons, bar widths, assets and non-overlapping time periods. Record every attempted configuration in the trial registry before inspecting results.
- Export only OOS predictions to the execution simulator; include delay, spread, fees, slippage and participation impact before discussing economic value.

The returned BH family covers the model families in this run only. It is not programme-wide correction across all historical and future trials. Circular shifts assume approximate stationarity and are a diagnostic, not a universal null. Block length is horizon-aware but should be sensitivity-tested.

## Falsification and robustness checklist

1. H21 should fail to add value if the tail interaction is redundant with linear OFI, momentum or volatility.
2. H22 should fail if buy/sell and state interactions do not improve paired OOS comparisons or are unstable across folds.
3. H23 should fail if lagged flow contributes no incremental information after current OFI and price baselines.
4. Repeat with 10/30/60/120-second bars where sample size permits; do not pool different sampling units.
5. Repeat horizons 1, 2 and 5 event bars, with the complete horizon × family search disclosed.
6. Report tail-state prevalence and volatility-state prevalence. If states are sparse, mark the result underpowered.
7. Check asset, period and fold stability; use date-clustered or panel-aware inference before cross-asset claims.
8. Compare gross predictive diagnostics separately from net execution outcomes.
9. Preserve null, failed and abandoned configurations in the registry.

## Data limitations

The Binance Spot aggTrades archive provides trade timestamp, price, quantity and aggressor-side information. It does not contain the full order book, queue sizes, passive limit-order additions, cancellations, hidden liquidity, or participant identities.

Accordingly, H21's flow-tail state is not a direct estimate of latent liquidity-demand tails; H22's volatility state is not a quote-depth regime; and H23 is not a fitted Hawkes or structural propagator model. The suite cannot validate passive market impact or liquidity replenishment without order-book/order-message data.

Synthetic data is used only for deterministic software tests. No synthetic performance is empirical evidence.

## Research basis and adaptations

- Çetin, Lin & Livieri (2026), When large trades are not news: Liquidity tail risk and price discovery, arXiv:2607.01198. Motivates separating large observed flow from its information content; our observable proxy is narrower than their latent liquidity-demand model.
- Hafsi, Lillo & Szymanski (2026), Calibration of Passive Market Impact with a Queue-Sensitive Propagator Model, arXiv:2610.38442. Motivates state-dependent price sensitivity; queue-sensitive components are excluded because this project lacks book depth.
- Elomari-Kessab et al. (2024), Microstructure Modes, arXiv:2405.10654. Motivates coarse-graining and joint flow/return dynamics; our bars are not their order-by-order coarse-grained modes.
- Tripathi, Dixit & Vipul (2021), Information content of order imbalance in an order-driven market: Indian Evidence, Finance Research Letters 41, 101863, DOI: 10.1016/j.frl.2020.101863. Motivates horizon sensitivity and emerging-market replication; NSE order-book evidence is not transferred as a claim about crypto trades.
- Li, Chen & Xing (2023), A multifactor regime-switching model for inter-trade durations in the high-frequency limit order market, Economic Modelling 120, 106082, DOI: 10.1016/j.econmod.2022.106082. Motivates duration/regime distinctions; this suite does not infer trader types or fit a duration regime-switching model.

## Open-source implementation patterns adapted

- Microsoft Qlib: modular data/feature/model/evaluation workflow and experiment recording. Adapted as a shared feature builder and matched OOS ablation rather than importing Qlib's data stack.
- Microsoft RD-Agent: explicit factor hypotheses and iterative research workflow. Adapted as registered, falsifiable hypothesis variants; automated search is not introduced here.
- vectorbt: composable research/backtest and interactive visualization pattern. Adapted by keeping prediction diagnostics separate from the common execution simulator.
- LobIQ: formula-to-test traceability, later-period walk-forward reporting and willingness to publish negative results. Adapted through causal feature tests and explicit null-result interpretation; its L3/ITCH capabilities are not claimed here.

## References

1. https://arxiv.org/abs/2607.01198
2. https://arxiv.org/abs/2610.38442
3. https://arxiv.org/abs/2405.10654
4. https://doi.org/10.1016/j.frl.2020.101863
5. https://doi.org/10.1016/j.econmod.2022.106082

# H21–H23 research notes and open-source adaptations

This note records why the next ALPHAFORGE suite exists and which public implementations informed its engineering choices. Literature motivates falsifiable tests; it is not evidence that these hypotheses work on our data.

## Research synthesis

### 1. Large flow is not synonymous with information

Çetin, Lin and Livieri (2026, arXiv:2607.01198) model uninformed liquidity demand with heavy tails. In their equilibrium, an unusually large trade can remain consistent with a liquidity shock rather than immediately revealing private information; heavy tails flatten impact and slow finite-horizon price discovery. ALPHAFORGE does not observe the latent demand decomposition. H21 therefore tests a narrower proxy: whether signed executed flow is unusually large relative to its own strictly prior empirical distribution, and whether the interaction adds OOS information beyond linear OFI, momentum and volatility.

### 2. Price sensitivity depends on liquidity state

Hafsi, Lillo and Szymanski (2026, arXiv:2610.38442) develop a queue-sensitive propagator in which price response depends on available best-quote volume. That order-book state is unavailable in aggTrades. H22 tests directional asymmetry and interactions with observable volatility and flow-tail states, while declining to call these variables depth or queue liquidity.

### 3. Coarse-graining matters

Elomari-Kessab et al. (2024, arXiv:2405.10654) separate raw and binned price changes and study joint price/flow modes. Their analysis warns that microstructure jitter and bid-ask bounce can dominate very fine sampling. ALPHAFORGE's non-empty trade-time bars are not equivalent to their two-stage coarse-graining. H23 tests a short lagged-flow transmission profile and requires bar-width and horizon sensitivity rather than asserting that one bucket size is universal.

### 4. Horizon and market context matter

Tripathi, Dixit and Vipul (2021) study 195 active NSE stocks and report that order-imbalance predictability is strongest over short horizons and fades at longer intraday horizons. This motivates testing horizons 1, 2 and 5 event bars and later replication in Indian order-driven equities, but it does not establish that crypto aggressor-flow has the same decay.

Li, Chen and Xing (2023) model inter-trade durations with state-dependent regime switching. This motivates keeping event-time and clock-time interpretations explicit. The current suite does not fit their duration model or infer trader identities.

## Engineering patterns from public repositories

| Repository | Reusable pattern | Adaptation in ALPHAFORGE | Not copied / not claimed |
|---|---|---|---|
| [Qlib](https://github.com/microsoft/qlib) | Separated data, features, model training, evaluation and experiment recording | One shared feature builder, fixed fold schedule, named model ablations | No dependency on Qlib data handlers or benchmark data |
| [RD-Agent](https://github.com/microsoft/RD-Agent) | Explicit factor research loop and candidate tracking | H21–H23 are registered as distinct hypotheses with separate failure conditions | No unconstrained LLM factor mining |
| [vectorbt](https://github.com/polakowo/vectorbt) | Composable research and rich interactive plotting | OOS comparison and state diagnostics rendered in Plotly | Forecast IC is not reported as strategy P&L |
| [LobIQ](https://github.com/Yash-Awasthi/LobIQ) | Formula-level documentation, tests, dated walk-forward evidence and publication of negative results | Each feature has timing tests; every family has a named baseline and paired comparison | No use of L3 queue/ITCH features unavailable in our dataset |

## Practical research sequence

1. Run H21–H23 on checksummed Binance aggTrades archives across multiple symbols and dates.
2. Freeze configurations before examining holdout performance.
3. Repeat across 10/30/60/120-second bars and horizons 1/2/5 without pooling sampling units.
4. Inspect paired block-bootstrap intervals, fold stability, tail-state prevalence and q-values.
5. Re-run on an untouched later period.
6. Export OOS predictions to the existing execution simulator and test costs, turnover and capacity.
7. Upgrade to queue-sensitive hypotheses only after acquiring valid L2/L3 order-book or order-message data.

## References

- Çetin, U., Lin, M. & Livieri, G. (2026). When large trades are not news: Liquidity tail risk and price discovery. arXiv:2607.01198. https://arxiv.org/abs/2607.01198
- Hafsi, Y., Lillo, F. & Szymanski, G. (2026). Calibration of Passive Market Impact with a Queue-Sensitive Propagator Model. arXiv:2610.38442. https://arxiv.org/abs/2610.38442
- Elomari-Kessab, S., Maitrier, G., Bonart, J. & Bouchaud, J.-P. (2024). Microstructure Modes. arXiv:2405.10654. https://arxiv.org/abs/2405.10654
- Tripathi, A., Dixit, A. & Vipul (2021). Information content of order imbalance in an order-driven market: Indian Evidence. Finance Research Letters, 41, 101863. https://doi.org/10.1016/j.frl.2020.101863
- Li, Z., Chen, X. & Xing, H. (2023). A multifactor regime-switching model for inter-trade durations in the high-frequency limit order market. Economic Modelling, 120, 106082. https://doi.org/10.1016/j.econmod.2022.106082

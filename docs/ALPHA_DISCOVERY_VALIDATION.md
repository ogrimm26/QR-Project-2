# Alpha generation and discovery validation contract

Status: development and synthetic-validation protocol. Passing these tests
establishes software behaviour, not a market alpha or an investable strategy.

## Research design

The alpha pipeline has four separate responsibilities:

1. **Generation:** create candidates from an explicit, finite feature grammar.
2. **Selection:** rank candidates using only inner, chronological training folds.
3. **Evaluation:** score the selected candidate on outer walk-forward observations
   that were not used to choose the candidate.
4. **Promotion:** require complete family accounting, independent confirmation,
   and cost-aware execution analysis before making stronger claims.

A candidate that wins a discovery search is not thereby validated. Synthetic
market-like data is a software test fixture only.

## Required automated tests

| Contract | Test fixture | Required behaviour |
|---|---|---|
| Finite search space | H11 expression library | Candidate count is bounded and feature/operator inventory is inspectable. |
| Causal feature construction | Prefix versus full-history feature generation | Appending future rows cannot alter any earlier feature value. |
| Nested selection | Chronological outer and inner splits | Candidate selection uses only outer-training data; the outer test fold is never used to select its expression or orientation. |
| Planted-signal recovery | Synthetic OHLCV with a known lagged volume-surprise effect | A real, deliberately strong causal signal is recovered out of sample. |
| Null calibration | Independent synthetic returns and features | Search does not routinely manufacture a large OOS effect from a null fixture. |
| Future perturbation | Change price and volume observations strictly after the first fold's final label | First-fold candidate identity, predictions and targets remain exactly unchanged. |
| Matched comparison | Candidate and baseline predictions | Comparisons use identical timestamps and realised targets. |
| Determinism | Fixed inputs and seeds | Repeated runs produce identical candidate selections and predictions. |
| Search accounting | Preregistered family and append-only trial ledger | Failed, rejected and abandoned variants remain visible and count toward the declared search family. |
| Economic gate | Matched OOS predictions through conservative/stressed costs | No candidate passes on gross performance alone. |

H11 now fingerprints its finite grammar and returns scored/rejected
candidate audit rows plus exact inner-fold candidate-attempt counts. Tests
verify that the budget arithmetic reconciles and that repeated fixed-seed runs
reproduce predictions, selections, audits and budget metadata. H11 also tests
prefix-causality, planted-signal recovery, null behaviour and future-data
perturbation. H24 tests planted depth-signal recovery, a null fixture and
first-fold invariance under future perturbation. The shared research suite
separately tests evaluation and selection-bias primitives. Repository-wide
trial-family accounting and an untouched final holdout remain additional
promotion gates.

## Candidate-generation controls

- Keep the grammar finite, typed and versioned. Record feature provenance,
  operator arity, rolling-window bounds and maximum expression complexity.
- Use numerically safe operators: guarded division, bounded powers, finite
  transforms and explicit missing-value propagation.
- Reject constant, duplicate and near-duplicate candidates before expensive
  evaluation. Preserve a similarity/diversity audit rather than allowing
  a high-scoring pool to collapse to one formula family.
- Record the complete generation trajectory: seed, grammar version, search
  budget, candidates proposed, candidates invalidated, duplicates, failures,
  survivors and selection scores.
- Any LLM, evolutionary or MCTS generator must propose candidates only. It
  must not control its own evaluation split, choose which failures are kept,
  or promote a result based on a development score.

## Statistical and economic gates

- Use point-in-time features and an explicit decision timestamp.
- For forward horizon H, purge at least the overlapping label interval and
  embargo the required adjacent observations. Prefer interval-aware purging
  for irregular event-time labels; a fixed bar-count gap is not a universal
  substitute for label-interval metadata.
- Keep hyperparameter, feature, expression, universe, horizon and model
  selection inside the training portion of each outer fold.
- Register the entire permitted family before the evaluation. Apply the
  declared multiplicity correction to the full family, not only the winning
  candidate or the survivors.
- Report fold-level and pooled results, paired incremental performance against
  a named baseline, dependence-aware uncertainty, null/placebo diagnostics,
  and cost-stress results.
- Reserve a final later chronological holdout for one frozen evaluation.
  Any modification after viewing it consumes that holdout.
- Treat DSR, PBO/CSCV, Reality Check/SPA and block-bootstrap intervals as
  complementary diagnostics. None repairs leakage, missing trials, bad data,
  or misspecified costs.

## External methods reviewed

| Source | Useful method | QR2 integration decision |
|---|---|---|
| [AlphaCFG](https://github.com/HanYang544/AlphaCFG) and [Alpha discovery via grammar-guided learning and search](https://arxiv.org/abs/2601.22119) | Typed syntax/semantic grammars, explicit expression-size bounds, MCTS generation and tree-similarity-aware pools. | Borrow grammar/version metadata, complexity bounds, structural duplicate tests and diversity accounting. Do not add its neural MCTS stack until the simple finite grammar is demonstrably insufficient. Repository license inspected: MIT. |
| [Microsoft Qlib](https://github.com/microsoft/qlib) | Separation of data, feature, model, evaluation, portfolio and execution contracts. | Continue modular separation; do not replace the microstructure-specific data contracts with a broad factor framework. |
| [Microsoft RD-Agent](https://github.com/microsoft/RD-Agent) and [R&D-Agent-Quant](https://arxiv.org/abs/2505.15155) | Iterative research/development/feedback loop and joint factor/model iteration. | Use as a supervised idea-to-test workflow. Human-approved preregistration, fixed splits and append-only trial history remain mandatory. |
| [AlphaSeek](https://arxiv.org/abs/2608.13913) | Trajectory-level factor discovery, controlled mutation/crossover and redundancy-aware factor libraries. | Use candidate ancestry and diversity as ledger fields; do not use in-sample score feedback to promote discoveries. |
| [AlphaForge (AAAI 2025)](https://github.com/dulyhao/alphaforge) and [paper](https://arxiv.org/abs/2406.18394) | Two-stage factor mining followed by dynamic factor selection/combination. | Treat candidate generation and factor combination as separate experiments. Test whether ensemble weights improve stability only on later OOS windows. No root LICENSE file surfaced in this audit; do not copy code before licence review. |
| [AutoAlpha](https://github.com/bigsuperFishfish/AutoAlpha) and [paper](https://arxiv.org/abs/2002.08245) | Hierarchical evolutionary generation and quality-diversity search. | Useful alternative candidate-generation baseline; compare on equal search budgets and a common frozen evaluation contract. |
| [purgedcv](https://github.com/eslazarev/purged-cross-validation) | Purged/embargoed splitters, CPCV path reconstruction and PSR/DSR support. | Use as an implementation benchmark for interval-aware split tests and path diagnostics. Keep QR2's current splitter until label intervals are standardised; do not add a dependency solely for API similarity. Repository declares MIT. |
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | L2/L3 market replay, feed/order latency models and queue-position-aware fills; includes Bybit examples. | Use as a later execution-replay benchmark for H24 forecasts and cost assumptions, not as the alpha discovery engine. Replay does not model market impact, and taker fills can be optimistic for large orders. Repository license inspected: MIT. |
| [FactorEngine](https://arxiv.org/abs/2603.16365) | Separates factor-logic revision from parameter tuning and records experience from failed attempts. | Keep logic changes and parameter variants as separate registered trial dimensions. |
| [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003) | Order-flow imbalance and depth as a microstructure mechanism. | Keep H24's depth-normalised incremental-information comparison against trade-flow baselines; require real same-venue book data for empirical claims. |

## H25 implementation status

The Bybit replay now computes five disjoint, price-weighted depth shells:
L1, L2-L5, L6-L10, L11-L50 and L51-L100. Each shell reports bid notional,
ask notional and normalized imbalance. A shell is marked missing unless both
sides contain the complete rank interval; it is never silently computed from
a truncated book. The new `alphaforge.h25_depth_shells` feature builder keeps
invalid samples on the timestamp axis while setting their alpha features to
missing. Tests cover exact shell arithmetic, non-overlap/reconciliation,
truncated coverage, invalid books, duplicate timestamps and required schema.

This is a measurement/feature stage, not yet a complete H25 alpha experiment.
The next step is to add matched purged walk-forward comparisons against H24
cumulative depth and same-venue trade flow, then register the full
asset × shell × horizon × specification family before looking at confirmatory
results.

## H24 follow-up candidate: disjoint depth-shell alpha (proposed H25)

The current Bybit pipeline emits cumulative top-1/5/10/20 quantity imbalance.
That is not equivalent to measuring independent depth shells. A useful next
experiment is to compute buy/sell *notional* within disjoint bands such as
L1, L2-L5, L6-L10, L11-L50 and L51-L100, then normalize each band:

\[
I_{a:b,t} =
\frac{\sum_{i=a}^{b} p^{bid}_{i,t}q^{bid}_{i,t}
      -\sum_{i=a}^{b} p^{ask}_{i,t}q^{ask}_{i,t}}
     {\sum_{i=a}^{b} p^{bid}_{i,t}q^{bid}_{i,t}
      +\sum_{i=a}^{b} p^{ask}_{i,t}q^{ask}_{i,t}}
\]

This aligns the measurement more closely with Gupta and Kumar (2025), who use
NSE order-book and trade-book data from 2014–2018 and report that deeper levels
contribute to short-horizon price discovery after controlling for returns,
volume and trade imbalance. Their market and sampling design are not the same
as Bybit linear derivatives, so this is motivation for replication, not an
assumption that the result transfers.

**Proposed H25 validation contract:** add disjoint shell features using actual
level prices and quantities; verify shell sums are disjoint and reconcile to
cumulative totals; test each band under a synthetic planted-only-in-that-band
signal; include zero-depth, truncated-book, crossed-book and stale/invalid
snapshot cases; test prefix causality and future perturbation; compare each
shell with L1, cumulative H24 features and same-venue trade-flow on identical
timestamps and targets; apply one correction across the complete
asset × shell × horizon × specification family. The current replayer can be
configured for up to 500 levels, but its published features presently stop at
cumulative top-20. H25 therefore requires an explicit feature-builder change
and its own synthetic tests before any empirical claims.

## Relevant methodological papers

- Bailey and López de Prado, [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551): selection-aware Sharpe interpretation under multiple trials and non-normality.
- Bailey et al., [The Probability of Backtest Overfitting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253): CSCV/PBO as a selection-instability diagnostic, not a chronological deployment simulation.
- Arian et al. (2024), [Backtest overfitting in the machine learning era](https://doi.org/10.1016/j.knosys.2024.112477): controlled comparisons of OOS validation methods; use its synthetic controlled-experiment framing, not a universal claim that one splitter always dominates.
- Cont, Kukanov and Stoikov (2014), [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003): empirical link between order-flow imbalance, price changes and market depth.
- Tripathi, Dixit and Vipul (2021), [Information content of order imbalance in an order-driven market: Indian Evidence](https://doi.org/10.1016/j.frl.2020.101863): a useful Indian-market motivation; the reported horizon dependence should be treated as a hypothesis to replicate, not imported as a QR2 result.
- Gupta and Kumar (2025), [Information Content of an Open Limit-Order Book: Indian Evidence](https://doi.org/10.37625/abr.28.1.34-64): uses NSE order-book and trade-book data, separates L1, L2–L5, L6–L10, L11–L50 and L51–L100 bands, and reports incremental short-horizon information from deeper levels. This motivates the proposed disjoint-shell H25 replication above; it is not evidence about Bybit.

## Claim discipline

A green test suite means the implementation satisfies its specified software
contracts. It does not show that the data feed is representative, the candidate
is novel, the feature is economically incremental, the cost model is calibrated,
or a strategy is profitable. QR2 should keep each of those claims separately
evidenced and reproducible.


## H25 execution contract

Build a same-venue panel with at least 100 L2 levels so all five shells are
observable:

```bash
python scripts/build_bybit_microstructure_panel.py \
  --trade-archive PATH_TO_TRADES.zip \
  --book-archive PATH_TO_ORDERBOOK.zip \
  --bar-seconds 1 --book-sample-ms 1000 --depth-levels 100 \
  --output-dir data/processed/bybit
```

The output contains the disjoint shell imbalance columns alongside the
existing trade-flow and cumulative-depth measurements. H25's Python entry
point is `alphaforge.h25_depth_shell_suite.run_h25_depth_shell_suite`.
Use the same frozen panel, horizon list, split configuration and random seed
for every shell comparison. The current multiplicity correction covers the
five shells × requested horizons within one symbol/panel; do not interpret
per-symbol q-values as global multi-symbol control.

Synthetic H25 recovery is a positive control only. A real-data result must
also survive feed-gap and stale-book filters, alternate sample frequencies,
subperiod analysis, placebo horizons, cost stress and an untouched later
chronological holdout. The baseline comparison is predictive, not a trade
simulation.

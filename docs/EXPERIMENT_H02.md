# H02 — Trade-sign entropy innovation

## Research question

Does the recent concentration of buyer-initiated versus seller-initiated trades contain incremental information about the next price move, beyond signed-volume imbalance and return momentum?

The nontrivial hypothesis is conditional: entropy may distinguish a one-sided flow regime from a mixed flow regime even when net signed volume is similar. We test whether entropy and its interaction with order-flow imbalance improve out-of-sample prediction.

## Novelty boundary

Trade-sign entropy, order-flow imbalance and nonlinear price prediction are not individually new concepts. The research contribution sought here is a falsifiable, implementation-level combination:

1. Compare entropy alone against flow and momentum baselines.
2. Test entropy innovations rather than only entropy levels.
3. Test signed-flow × entropy interactions.
4. Evaluate multiple model families using identical chronological folds.
5. Falsify apparent predictability with circular-shift nulls that preserve the serial structure of each series.
6. Adjust the family of model-level p-values using Benjamini-Hochberg.

We make no priority claim that this combination has never been studied. The empirical work must establish whether it adds robust incremental information on the selected data.

## Data contract

Input trade table:

- timestamp: event timestamp; parsed as UTC.
- price: positive trade price.
- size: non-negative base-asset quantity.
- side: +1 for buyer-initiated/taker-buy trade, -1 for seller-initiated/taker-sell trade.

The aggressor-side convention must be checked against the source adapter. Missing or ambiguous aggressor side must not be silently inferred.

## Feature construction

For each fixed-width event-time bar:

- signed volume: sum(side × size)
- OFI proxy: signed volume / total volume
- sign entropy: -p_buy log(p_buy) - p_sell log(p_sell)
- entropy innovation: current entropy less its trailing mean
- short and medium momentum
- OFI × entropy and OFI × entropy-innovation interactions
- rolling return volatility

The entropy is a bar-level two-category Shannon entropy. It is not the entropy rate of the full trade sequence and should not be described as such.

## Model comparisons

- Momentum baseline
- Flow baseline
- Entropy-only model
- Interaction model

Each feature family is evaluated with Ridge and histogram gradient boosting. Imputation and scaling are fitted inside each training fold.

## Validation

- Expanding chronological walk-forward splits.
- Label horizon embargo between train and test.
- No random shuffling.
- One event-bar execution delay: the target for a feature row at bar t is
  `log(close[t + d + h] / close[t + d])`, with d=1 and horizon h.
- Purge at least h bars because train and test label intervals share the same
  execution delay.
- Pooled out-of-sample Spearman IC and directional hit rate at each forecast horizon.
- Horizon-decay profile across a preselected suite (dashboard default: 1, 5 and 10 event bars; choices also include 2 and 20).
- Circular-shift null test, shifting the target relative to predictions while retaining each series' serial pattern.
- Benjamini-Hochberg adjustment jointly across every selected horizon × feature-family × model comparison.

Circular-shift inference assumes approximate stationarity of the evaluated segment. It is a diagnostic, not a guarantee of valid inference under arbitrary nonstationarity. The number of tested feature families and variants must be recorded as the research programme expands.

## Limitations

- The current data adapter fetches recent public trades only. It does not create a point-in-time historical archive.
- Trade bars are event-time bars: empty clock intervals are absent. A horizon of one means the next observed bar, not necessarily a fixed number of seconds. Horizon decay is therefore expressed in event bars; do not compare it directly with clock-time horizons from other sampling schemes.
- Bar-close features are not immediately executable at that same close. The
  H02 target now incorporates a one-bar execution delay, but any economic
  study must still use the common cost-sensitive execution simulator.
- The current dashboard reports predictive diagnostics, not a cost-adjusted strategy result.
- Results on one crypto pair cannot be generalised to equities, futures or other venues.

## Literature motivating the design

- Briola, Bartolucci & Aste (2025), *Deep limit order book forecasting: a microstructural guide*. https://doi.org/10.1080/14697688.2025.2522911
- Xu et al. (2026), *Ascertaining price formation in financial markets with machine learning: Evidence from Chinese stocks*. https://doi.org/10.1016/j.pacfin.2025.103029
- Nikolopoulos (2026), *Spurious Predictability in Financial Machine Learning*. https://arxiv.org/abs/2604.15531

The first two motivate richer, state-aware microstructure features; the third motivates treating the entire search process as a potential source of spurious predictability.


## Uncertainty and reproducibility record

The current H02 summary adds a paired moving-block bootstrap 95% interval for pooled out-of-sample Spearman IC. The default block length is max(5, 2 × forecast horizon), capped at the available sample length. This is a transparent starting convention, not an optimised or universally valid block length; sensitivity to alternative lengths should be examined. The interval is conditional on the pooled OOS sample and does not correct model selection or nonstationarity.

The experiment report records bar width, forward-return horizon, expanding-fold count, training minimum, embargo, target expression, decision timestamp, feature-family names and random seeds (17 for histogram gradient boosting; 19 for circular-shift and block-bootstrap resampling). The dashboard ledger additionally fingerprints the uploaded trade file with SHA-256 and stores the configuration separately from each run.

The in-experiment BH adjustment covers the eight model/feature-family comparisons in one H02 run. The ledger's separate family-wide BH view recomputes adjusted values across p-values from all registered runs. It cannot account for experiments that were run but never registered; register every attempted variant, including failed and null results.


## Multi-horizon evaluation contract

The shared summarize_multi_horizon_predictions function accepts timestamped OOS prediction rows with a positive integer horizon_bars column. It evaluates each horizon separately using the same pooled IC, block-bootstrap interval, circular-shift diagnostic and fold-level stability fields as the single-horizon report. It then recomputes Benjamini-Hochberg q-values across the complete horizon × feature-family × model family.

Each horizon is trained and evaluated independently by the H02 runner; this does not mean a single model is predicting multiple targets from one fit. The same source observations may appear at multiple horizons, so the resulting tests are dependent. BH is the declared exploratory correction, not a claim that dependence assumptions or researcher degrees of freedom have vanished. A final untouched period and a pre-registered horizon/model family remain necessary before confirmatory claims.

The shared evaluator also reports paired incremental rank-IC differences versus the momentum baseline at each horizon. Comparisons use matched timestamps and identical realised targets, stratified by model family, with moving-block bootstrap intervals. These intervals quantify sampling uncertainty in the paired IC difference; they are not transaction-cost-adjusted returns and do not replace a common execution simulation.

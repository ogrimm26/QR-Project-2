# H19 — World currency order-flow transmission

## Research question

Does a common factor in international currency order flow, and the cross-currency disagreement around it, predict the cross-section of cryptocurrency returns?

## Mechanism

Anastasopoulos et al. (2026) study international order flows denominated in 11 major currencies and report explanatory and out-of-sample predictive power for cryptocurrency returns. H19 proposes a transparent replication/control layer:
- standardise each currency's net order flow against its own lagged rolling history;
- compute the cross-currency median z-score;
- measure the breadth of positive currency-flow shocks;
- measure cross-currency dispersion;
- merge those global features into a crypto asset/date panel.

The feature builder is data-gated. It does not fit a model or claim that the published results have been replicated.

## Data contract

Currency-flow panel: date, currency, net_order_flow. Crypto panel: date, asset, return_1. Dates must represent a common information cutoff at which all currency-flow observations are already available. If FX market closes or publication times differ, shift each observation to its first eligible crypto decision date before using it. Duplicate date/currency or date/asset rows are rejected. At least five currencies are required by default.

## Falsifiable tests for a future experiment

1. Compare target-only crypto predictors with global flow, currency breadth and dispersion features.
2. Use expanding walk-forward folds with a horizon purge and a paired block-bootstrap IC difference.
3. Test leave-one-currency-out stability and whether the global factor dominates individual currency signals.
4. Test across crypto assets, market-cap groups, regimes and alternative currency-flow definitions.
5. Include FX/crypto execution timing, transaction costs and data publication latency.

## Limitations

The source study uses international currency order-flow data, not public crypto aggTrades. Currency-level flow is not interchangeable with spot FX returns or volume. The date alignment requirement is substantive: using a flow value before it is observable creates look-ahead bias. The current code is a feature builder only.

## Research grounding

- Anastasopoulos, Gradojevic, Liu, Maynard & Tsiakas (2026), *Order flow and cryptocurrency returns*, Journal of Financial Markets 79, 101047. https://doi.org/10.1016/j.finmar.2026.101047. The study examines world order flow denominated in 11 major currencies and its predictive content for cryptocurrency returns.
- Muhle-Karbe, Ouazzani Chahdi, Rosenbaum & Szymanski (2026), *A unified theory of order flow, market impact, and volatility*. https://arxiv.org/abs/2601.23172. This theoretical work motivates testing persistent core order flow and reaction flow separately rather than treating all observed flow as an interchangeable signal.

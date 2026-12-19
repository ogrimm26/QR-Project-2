# H11 — Complexity-regularised symbolic alpha discovery

## Research question

Can a constrained grammar discover interpretable feature transformations that generalise better than unconstrained feature mining?

## Current nested prototype

The implementation uses a finite grammar over daily OHLCV features: identity terms, signs, five-day changes, trailing percentile ranks and selected economically motivated interactions/ratios. Each expression receives a complexity score.

For every outer walk-forward fold, expression selection is performed only on inner purged chronological validation folds carved from the outer training sample. The objective is mean absolute inner-OOS Spearman IC minus a complexity penalty. Orientation is set from the signed inner-OOS IC; scale is estimated from the outer training signal. A fold-local Ridge baseline is evaluated on exactly the same outer test timestamps.

The outer test fold is never used to choose an expression, its sign, or the complexity penalty. The implementation is still a finite-grammar nested-selection prototype, not a genetic-programming or quality-diversity engine.

## Validation requirements

- Sensitivity to inner-fold count, validation-window length, grammar size and complexity penalty.
- A final untouched time period and cross-asset replication.
- White's Reality Check / Hansen SPA or an equivalent data-snooping correction across the full search.
- Stability of expression structure and coefficients across folds.
- Paired block-bootstrap IC difference versus the linear baseline.
- Turnover, costs, capacity and regime-conditioned performance.
- Complexity measured beyond tree depth: number of primitives, parameter count and sensitivity.

A high in-sample score is not evidence of alpha. The finite grammar is a hypothesis-generation tool, and all selected expressions remain exploratory.

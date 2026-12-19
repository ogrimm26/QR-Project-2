# H11 — Complexity-regularised symbolic alpha discovery

## Research question

Can a constrained grammar discover interpretable feature transformations that generalise better than unconstrained feature mining?

## Current prototype

The first implementation uses a finite grammar over daily OHLCV features: identity terms, signs, five-day changes, rolling percentile ranks and selected economically motivated interactions/ratios. Each expression receives a complexity score. Within every expanding training fold, expressions are ranked by absolute Spearman IC less a complexity penalty. The selected expression's orientation and scale are estimated on training observations only, then applied unchanged to the held-out fold.

This is a transparent baseline for later evolutionary search and quality-diversity methods; it is not yet a genetic-programming engine.

## Validation requirements

- Nested chronological validation for grammar and penalty selection.
- A final untouched time period and cross-asset replication.
- White's Reality Check / Hansen SPA or an equivalent data-snooping correction across the full search.
- Stability of expression structure and coefficients across folds.
- Turnover, costs, capacity and regime-conditioned performance.
- Complexity measured beyond tree depth: number of primitives, parameter count and sensitivity.

A high in-sample score is not evidence of alpha. The finite grammar is a hypothesis-generation tool, and all selected expressions remain exploratory.

# H04 — Impact convexity

## Research question

Does a nonlinear response to signed order flow contain information about subsequent returns beyond linear order-flow imbalance and conventional momentum/volatility features?

The hypothesis is not that a quadratic polynomial is a novel market-impact model. The experiment asks whether a simple, strictly trailing estimate of local impact curvature adds out-of-sample information in a controlled comparison.

## Features

From fixed-width trade bars, the pipeline estimates a trailing least-squares relation:

\[
|r_t| = a_t |OFI_t| + b_t |OFI_t|^2 + \epsilon_t.
\]

The quadratic coefficient \(b_t\) is a local curvature proxy. The signed interaction multiplies this coefficient by the sign and squared magnitude of current OFI. A separate rolling median of absolute return per unit absolute OFI measures impact sensitivity.

The experiment compares:
1. Momentum/volatility baseline.
2. Linear OFI augmentation.
3. Nonlinear impact features, including signed quadratic flow and estimated curvature.

All rolling estimates use current and past bars only. Models and imputers are fitted independently in each expanding walk-forward fold; the forward target is embargoed by its horizon.

## Interpretation and limitations

This is a reduced-form trade-bar proxy, not a structural Kyle lambda estimate and not an order-book impact curve. Trade-bar OFI is not quote-based OFI. Results can be sensitive to bar width, sparse trading, market regime and the choice of impact window.

A credible positive result must survive alternative bar widths and windows, symbol/time-period replication, block-bootstrap uncertainty, multiple-testing correction, and realistic spread/fee/slippage/latency assumptions. No empirical finding is claimed by the code alone.

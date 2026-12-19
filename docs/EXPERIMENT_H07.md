# H07 — Response-kernel term structure

## Research question

Does the *shape* of the lagged response of returns to signed-flow innovations contain information beyond current flow, momentum and volatility?

A trade-flow shock can have several components: immediate price pressure, delayed information incorporation, and temporary impact that later decays or reverses. H07 tests whether the estimated response profile—rather than a single contemporaneous flow statistic—helps forecast subsequent returns.

## Estimation

Trade prints are aggregated into event-time bars. For each lag k, the pipeline estimates a rolling slope linking flow innovation at s to return at s+k:

\[
\widehat{K}_{t,k}
=
\frac{\widehat{\operatorname{Cov}}_t(x_{s},r_{s+k})}
{\widehat{\operatorname{Var}}_t(x_s)+\lambda},
\qquad s+k\leq t,
\]

where x is OFI minus its trailing mean. At time t, only pairs whose return has already occurred are included. The regularisation constant in the denominator is a small numerical stabiliser, not a tuned model hyperparameter.

The feature vector contains the lag coefficients, kernel energy, signed area, peak absolute-response lag, early/late magnitude ratio and a coarse reversal-shape statistic.

## Experiment

Three Ridge model families are compared using expanding walk-forward folds:
1. Momentum and volatility baseline.
2. Current flow innovation plus baseline.
3. Full response-kernel profile and shape descriptors plus baseline.

Preprocessing is fitted separately inside each training fold. The target is the forward close-to-close log return over the selected event-bar horizon. Overlapping target labels are embargoed by the horizon. Pooled out-of-sample Spearman IC, directional accuracy, circular-shift p-values and BH-adjusted q-values are reported.

## Interpretation and limitations

This is a reduced-form predictive response profile, not a structural propagator model. Event-time bars are not equally spaced in clock time, and the current implementation uses trade-bar OFI rather than quote-based OFI. Kernel coefficients are noisy when flow innovations have little variation; the denominator stabiliser does not cure weak identification.

A positive result must survive alternative bar widths, lag counts and estimation windows; symbol and period replication; block-bootstrap uncertainty; multiple-testing correction across the wider research programme; and realistic spread, fees, slippage, latency and capacity assumptions. The experiment makes no empirical claim until real trade data is supplied.

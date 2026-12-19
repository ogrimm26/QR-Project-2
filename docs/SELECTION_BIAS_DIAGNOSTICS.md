# Selection-aware Sharpe diagnostics

ALPHAFORGE implements the Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR) in `alphaforge.selection_bias`.

## Probabilistic Sharpe Ratio

For a periodic return series, the observed Sharpe is compared with a declared benchmark Sharpe. The sampling adjustment uses sample skewness and non-excess kurtosis:

```
PSR = Phi(
    (SR_hat - SR_benchmark) * sqrt(n - 1)
    / sqrt(1 - skew * SR_hat + ((kurtosis - 1) / 4) * SR_hat^2)
)
```

Sharpes supplied to the test are per-period, matching the return frequency. Annualised Sharpes are included in the returned report for presentation; annualisation is not applied inside the probability calculation.

## Deflated Sharpe Ratio

DSR uses the expected maximum Sharpe across the declared trial set as the benchmark. The implementation estimates the trial-Sharpe centre and dispersion and applies the Gaussian extreme-value approximation described in the DSR literature.

```python
from alphaforge.selection_bias import deflated_sharpe_ratio

report = deflated_sharpe_ratio(
    strategy_returns,
    trial_sharpes=all_attempted_trial_sharpes,
    periods_per_year=252,
)
```

The trial list must include all attempted comparable variants, not only successful or retained candidates. Sharpes must use the same return frequency and comparable evaluation lengths.

## Interpretation and limitations

- DSR is a selection-aware Sharpe diagnostic, not a leakage test, causal test or profitability guarantee.
- The expected-maximum approximation assumes a roughly Gaussian distribution of trial Sharpes. Strongly non-Gaussian trial distributions make the approximation unreliable.
- Highly dependent trials violate the independent-trial intuition behind the extreme-value adjustment. Do not assume the raw trial count is an effective independent trial count.
- The result is only as complete as the experiment registry. Unrecorded human searches, discarded variants or external experiments are not corrected.
- Returns must be net of the stated execution-cost assumptions before making an economic claim.
- DSR does not replace untouched chronological confirmation, paired OOS comparison, capacity analysis or forward monitoring.

PBO and Reality Check / SPA are separate procedures and are not implemented by this module. Do not present DSR as a substitute for them.


## Sampling assumptions

The current PSR/DSR calculation uses the standard IID-return sampling
approximation. It does not adjust the effective sample size or Sharpe variance
for serial correlation, volatility clustering, overlapping forward returns,
or cross-sectional dependence. These effects can make the reported probability
too optimistic. Use non-overlapping evaluation returns where appropriate and
treat PSR/DSR as descriptive until dependence-aware inference is added. The
functions require one-dimensional return and trial-Sharpe arrays; they reject
flattened panels rather than treating multiple assets as one time series.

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


## Probability of Backtest Overfitting

The module and dashboard implement combinatorially symmetric
cross-validation (CSCV) PBO. In the dashboard's Selection-bias laboratory,
upload a CSV with time observations in rows and strategy variants in columns.
The same matrix can be passed directly to the library:

```python
from alphaforge.selection_bias import probability_of_backtest_overfitting

pbo = probability_of_backtest_overfitting(
    strategy_return_matrix,
    n_blocks=8,
    metric="sharpe",
)
```

The implementation partitions the chronological sample into contiguous
blocks, evaluates every half-block in-sample / complementary out-of-sample
combination, selects the in-sample winner, and records its relative OOS rank
among all submitted variants. PBO is the fraction of partitions in which the
selected strategy ranks below the OOS median. The default eight blocks produce
70 partitions; the function refuses partition counts above the explicit
`max_combinations` limit rather than silently sampling.

PBO is a diagnostic of selection instability across the supplied strategy
matrix. CSCV is not a forward-in-time deployment simulation and its partitions
can train on blocks that occur after the test blocks. Keep it separate from
chronological walk-forward and untouched final-holdout results. The result is
only meaningful if the columns include the full comparable strategy search,
including discarded candidates.


## White's Reality Check

The module and dashboard implement a max-statistic White Reality Check for a
declared strategy family against an aligned benchmark. In the dashboard,
choose a benchmark column (which is excluded from the candidate family) or
use a zero-return benchmark. It uses a circular stationary
bootstrap with geometric block lengths, recentres each strategy's excess
returns under the joint null, and compares the observed best mean excess return
with the bootstrap distribution of the maximum across all submitted variants.

```python
from alphaforge.selection_bias import white_reality_check

report = white_reality_check(
    strategy_return_matrix, benchmark_returns,
    n_bootstrap=999, average_block_length=10,
)
```

The p-value is selection-adjusted across the submitted strategy columns. It
depends on the completeness of that family and on the block-length choice.
The dashboard can append the complete diagnostics and input fingerprint to the
experiment ledger; pre-register the displayed configuration and append a
`started` event before running it to bind the result to a trial family.
Report sensitivity to plausible average block lengths. This implementation
is White's Reality Check, not Hansen's SPA test; the latter's studentisation
and consistent treatment of poor alternatives remain separate work. Neither
procedure replaces a chronological final holdout.


## Multiple-testing adjustment

The project provides both Benjamini–Hochberg and
Benjamini–Yekutieli adjustments in `alphaforge.falsification`.
BH is appropriate under independence or suitable positive dependence among
valid p-values. BY multiplies the BH adjusted values by the harmonic factor
and controls FDR under arbitrary dependence, at a substantial power cost.
Both procedures require valid marginal p-values and a complete, prospectively
defined test family. They do not account for unregistered experiments or
researcher degrees of freedom outside the supplied family.


## Research references

- Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of
  Backtest Overfitting*, Journal of Computational Finance 20(4).
  https://doi.org/10.21314/JCF.2016.322
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality*, Journal of
  Portfolio Management 40(5).
  https://doi.org/10.3905/jpm.2014.40.5.094
- White (2000), *A Reality Check for Data Snooping*, Econometrica 68(5).
  https://doi.org/10.1111/1468-0262.00152
- Hansen (2005), *A Test for Superior Predictive Ability*, Journal of
  Business & Economic Statistics 23(4).
  https://doi.org/10.1198/073500105000000063

These papers motivate the diagnostics; the implemented procedures retain the
specific assumptions and limitations stated above.

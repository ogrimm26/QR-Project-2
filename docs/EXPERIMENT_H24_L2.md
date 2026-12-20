# H24 — displayed-depth imbalance and incremental price discovery

## Hypothesis

Same-venue displayed L2 depth imbalance and top-of-book microprice contain
out-of-sample information about short-horizon mid-price returns beyond
lagged price information and executed trade flow.

The test is deliberately incremental. A correlation between imbalance and
future returns is not sufficient: the L2 model must improve on a baseline
that already contains price history and same-venue signed trade flow.

## Mechanism and research basis

Order-flow imbalance (OFI) is a well-established short-horizon price-impact
variable. Cont, Kukanov and Stoikov (2014) relate price changes to order-book
supply/demand imbalance and show that depth conditions matter for impact.
Research on order-book imbalance and microprice motivates testing whether
visible bid/ask asymmetry adds information after executed flow is controlled.

The Indian NSE evidence of Tripathi, Dixit and Vipul (2021) reports that
order imbalance's predictive content is horizon-dependent and decays as the
forecast horizon lengthens. That motivates the short horizons here rather
than an assumption of persistent alpha.

Open-source methodology inspected:
- Microsoft Qlib: chronological evaluation and experiment tracking.
- DeepLOB implementations: common sample construction and strict separation
  of train/test preprocessing.
- The public LOB forecasting repository
  [Deep-Learning-for-High-Frequency-Limit-Order-Book-Forecasting](https://github.com/louisprp/Deep-Learning-for-High-Frequency-Limit-Order-Book-Forecasting):
  inspected for multi-horizon benchmark discipline, train-only normalization
  and common OOS samples. No model code is copied.
- The project keeps Ridge as the first benchmark. Deep networks are deferred
  until the simpler incremental test survives.

References:
- [Cont, Kukanov and Stoikov (2014), The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402)
- [Tripathi, Dixit and Vipul (2021), Information content of order imbalance in an order-driven market: Indian Evidence](https://doi.org/10.1016/j.frl.2020.101863)
- [Bybit order-book feed semantics](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook)
- [Bybit historical L2 and trade data guide](BYBIT_L2_DATA.md)

## Data contract

Input is the regularized same-venue Bybit microstructure panel produced by
scripts/build_bybit_microstructure_panel.py. One row is one bar-end decision
time. Empty trade bars have zero flow/count fields but retain missing OHLC;
book features are attached backward as-of at or before bar end. A row is
usable only when its book sample is valid and within the configured staleness
tolerance.

Required information includes:
- mid-price, spread and microprice basis points;
- depth imbalance at 1, 5, 10 and 20 visible levels;
- signed total, non-RPI and unknown-RPI trade size;
- signed trade count, total trade count and volume;
- book validity, book age and regular decision timestamps.

The panel must be a complete regular grid. The suite rejects duplicate,
irregular or non-finite decision timestamps rather than interpreting row
lags as fixed time intervals when they are not.

## Model families

| Family | Information set |
|---|---|
| price_quote | 1/5/10-bar mid returns, 10-bar realised volatility, spread and book age |
| trade_flow | price_quote plus signed volume, non-RPI/unknown-RPI signed volume, signed trade count, log volume and log trade count |
| H24_depth_1 | trade_flow plus 1-level depth imbalance and microprice basis |
| H24_depth_5 | trade_flow plus 5-level depth imbalance and microprice basis |
| H24_depth_10 | trade_flow plus 10-level depth imbalance and microprice basis |
| H24_depth_20 | trade_flow plus 20-level depth imbalance and microprice basis |

All models use the same Ridge estimator and matched timestamps. Imputation
and scaling are fitted inside each training fold only. Raw depth quantities
are not pooled across symbols or contract types; the model uses normalized
imbalance and microprice statistics.

## Targets and validation

- Forward target: log mid-price return from decision time t to t+h.
- Horizons: 1, 5 and 10 one-second bars by default.
- Invalid book observations anywhere from t through t+h invalidate that
  label. No stale depth is carried through a sequence gap.
- Expanding chronological folds with a purge at least as long as the target
  horizon.
- The paired comparison is each H24 depth family versus trade_flow on
  identical timestamps and realised targets.
- Moving-block bootstrap intervals and centered block-bootstrap p-values
  quantify paired OOS IC differences.
- Circular-shift tests provide a separate diagnostic for each model's OOS
  prediction/target association.

## Multiplicity and decision rule

The primary incremental comparison family is the complete depth-band ×
horizon grid: 4 bands × 3 horizons = 12 paired comparisons per symbol.
Both BH and BY q-values are reported; BY is the conservative sensitivity
under arbitrary dependence when marginal p-values are valid. A depth/horizon
result is not promoted based on a raw p-value or cell-local q-value.

A candidate requires:
1. positive paired OOS Spearman-IC difference versus trade_flow;
2. a block-bootstrap interval whose lower bound is above zero;
3. global BY q below 0.05 across all 12 comparisons for that symbol;
4. consistent fold direction and replication on additional symbols;
5. a separate cost-aware evaluation before any economic claim.

Cross-symbol inference requires one additional correction across all
symbol-level primary p-values. Per-symbol q-values are not cross-symbol
q-values.

## Reproduction

    python scripts/fetch_bybit_orderbook.py --symbol BTCUSDT --market linear --start-date YYYY-MM-DD --end-date YYYY-MM-DD --depth auto
    python scripts/fetch_bybit_trades.py --symbol BTCUSDT --market linear --start-date YYYY-MM-DD --end-date YYYY-MM-DD
    python scripts/build_bybit_microstructure_panel.py --trade-archive <trade.csv.gz> --book-archive <book.data.zip> --bar-seconds 1 --book-sample-ms 1000 --depth-levels 20 --tolerance-ms 1000

Then load the resulting Parquet panel and call
alphaforge.h24_l2_imbalance.run_h24_l2_imbalance_suite. The dashboard also
accepts the Parquet panel directly, renders OOS IC comparisons and a paired
incremental-IC heatmap, and can append the result to the immutable experiment
ledger. The returned prediction frame contains timestamped OOS predictions;
the report contains global inference, paired comparisons and fold diagnostics.

## Current status

H24 is registered as a prototype and the implementation is covered by
synthetic tests. No real Bybit panel has been evaluated in this change.
Therefore there is no empirical H24 result, no alpha claim and no execution
claim.

## Limitations

- The standard Bybit feed is aggregate L2, not L3; queue position and
  individual order identity are unavailable.
- RPI trades are retained separately, but RPI liquidity is excluded from the
  standard displayed book.
- One-second sampling cannot resolve sub-second queue dynamics.
- Public depth is capped at the archive's available 200/500 levels.
- The model is a predictive diagnostic, not an execution simulator or
  capacity estimate.

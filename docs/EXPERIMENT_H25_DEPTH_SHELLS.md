# H25 — disjoint price-weighted depth-shell information

## Research question

Do disjoint visible-book depth regions contain incremental short-horizon
mid-price information after controlling for lagged quote state and same-venue
executed trade flow?

H25 separates the book into five non-overlapping rank intervals:

- L1
- L2–L5
- L6–L10
- L11–L50
- L51–L100

For each shell, bid and ask displayed notional are computed from the actual
level prices and quantities. The normalized imbalance is
\[
I_{a:b,t}=\frac{B_{a:b,t}-A_{a:b,t}}{B_{a:b,t}+A_{a:b,t}},
\]
where each side is the sum of price × quantity over the shell. A shell is
missing unless the complete rank interval is present on both sides.

## Model comparison

The suite fits the same Ridge pipeline on matched expanding walk-forward folds:

| Family | Information set |
|---|---|
| price_quote | Lagged mid returns, realised volatility, spread and book age |
| trade_flow | price_quote plus same-venue signed flow, RPI-separated flow, trade count and volume |
| H25_shell_a_b | trade_flow plus one disjoint shell imbalance and microprice basis |

The forward target is the log mid-price return over the requested bar horizon.
Features are available at the decision timestamp; the forward label is used
only as the response. The sample eligibility rule uses decision-time book
validity and finite feature/target values, not future book-validity flags.
Chronological folds purge at least the forecast horizon.

The primary family is all five shell-versus-trade-flow paired comparisons
multiplied by all requested horizons for one symbol/panel. BH and BY q-values
are both reported. The model-level shift-test family is reported separately.
Cross-symbol or cross-specification claims require a joint correction across
the complete preregistered family; per-panel q-values do not provide it.

## Reproduction

Build a same-venue panel with at least 100 depth levels:

```bash
python scripts/fetch_bybit_orderbook.py --symbol BTCUSDT --market linear --start-date YYYY-MM-DD --end-date YYYY-MM-DD --depth auto
python scripts/fetch_bybit_trades.py --symbol BTCUSDT --market linear --start-date YYYY-MM-DD --end-date YYYY-MM-DD
python scripts/build_bybit_microstructure_panel.py \
  --trade-archive <trade.csv.gz> \
  --book-archive <book.data.zip> \
  --bar-seconds 1 --book-sample-ms 1000 --depth-levels 100 --tolerance-ms 1000
python scripts/run_h25_depth_shells.py \
  --panel data/processed/bybit/BTCUSDT_1s_microstructure.parquet \
  --output-dir artifacts/h25_depth_shells \
  --horizons 1,5,10 --splits 5 --min-train-bars 500
```

The runner accepts CSV or Parquet panels. It writes:

- `oos_predictions.csv`: timestamped out-of-sample forecasts and realised labels;
- `model_summary.csv`: model/horizon predictive diagnostics;
- `paired_comparisons_vs_trade_flow.csv`: primary incremental comparisons;
- `paired_comparisons_vs_price_quote.csv`: secondary comparisons;
- `h25_report.json`: fold diagnostics, inference scope, configuration and
  input SHA-256 provenance.

The input panel must be a single-symbol, complete regular bar-end grid. The
runner fails on unsupported formats, empty inputs, malformed panel schema,
irregular timestamps or invalid H25 configuration.

## Current evidence and promotion gates

The implementation is covered by synthetic tests for planted-signal recovery,
null behaviour, future perturbation invariance, prefix causality, timestamp
integrity, and artifact/provenance writing. These tests establish software
behaviour only.

**No real Bybit H25 archive result is established by the synthetic suite.**
A real-data run must be inspected for coverage, fold sufficiency, stability,
and data quality before interpreting p-values. Before any confirmatory claim:

1. Freeze the symbol, sample dates, shell set, horizons, model specification
   and complete trial family before reading confirmatory results.
2. Replicate on additional symbols and apply a single correction across the
   full registered symbol × shell × horizon × specification family.
3. Reserve a later untouched chronological holdout.
4. Evaluate frozen OOS predictions under explicit fees, spread, latency and
   slippage assumptions. Predictive IC is not an execution or profitability
   result.

## Measurement limitations

Bybit historical depth is aggregate L2, not individual-order L3. The feed does
not identify queue position, hidden liquidity or participant identity. The
standard displayed book excludes RPI liquidity; RPI trades are retained as a
separate flow category where supplied. One-second sampling does not resolve
sub-second queue dynamics. The study is a predictive diagnostic, not a
capacity estimate or calibrated market-impact model.


## Multi-symbol inference

Run one panel per distinct symbol with the joint runner:

```bash
python scripts/run_h25_multisymbol.py \
  --panel data/processed/bybit/BTCUSDT_1s_microstructure.parquet \
  --panel data/processed/bybit/ETHUSDT_1s_microstructure.parquet \
  --output-dir artifacts/h25_multisymbol \
  --horizons 1,5,10 --splits 5 --min-train-bars 500
```

The runner refuses duplicate symbols, fewer than two panels, and any
incomplete symbol run. It applies one global BH and BY correction across all
five shell-versus-trade-flow comparisons for every supplied symbol and
requested horizon. It also applies a separate global correction across all
symbol × model-family × horizon shift-test p-values. Per-panel q-values are
retained as diagnostics, not substituted for the joint q-values.

The report records each panel's filename, SHA-256, size, row count and time
range, plus the full run configuration and exact family scope. The correction
covers only the panels and specifications supplied to this invocation. Any
additional symbols, horizons, feature/model variants or repeated searches
must be included in a larger registered family; running the command again
does not erase prior research trials.


The Streamlit dashboard exposes the same joint workflow under **H25 ·
Multi-symbol confirmation**. Upload one processed CSV/Parquet panel per symbol,
freeze horizons and walk-forward settings, then inspect the joint shell
comparisons and download predictions, comparison tables and provenance.
The dashboard uses temporary working files; uploaded source files are not
modified.

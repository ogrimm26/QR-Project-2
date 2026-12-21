# Bybit historical L2 order-book data tier

## Why this data tier

The existing Binance aggTrades archive contains executed trades and aggressor
side, but no historical displayed depth. Bybit publishes historical order-book
files containing a full snapshot followed by incremental JSONL deltas. The
archive listing is the source of truth for available dates and depth; the
downloader does not hard-code a date at which the archive changed from 500 to
200 levels.

The official Bybit order-book feed documents snapshot/delta semantics:
a new snapshot replaces the local book; a zero quantity deletes a price
level; non-zero quantities insert or update a level; update ID u is used
for continuity and can reset to 1; cross-sequence seq is comparable across
depth streams but is not a consecutive message counter. The feed is L2
aggregate price-level data, not individual-order L3 data. Retail Price
Improvement (RPI) orders are not included in the standard feed.

References:
- [Bybit historical order-book archive](https://quote-saver.bycsi.com/orderbook/linear/)
- [Bybit public linear/inverse trade archive](https://public.bybit.com/trading/)
- [Bybit recent public trades API](https://bybit-exchange.github.io/docs/v5/market/recent-trade) — documents taker-side semantics and millisecond REST timestamps; the CSV archive uses a separate seconds-based timestamp field.
- [Bybit public order-book stream semantics](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook)
- [Bybit full-order-book synchronization and update-ID rules](https://bybit-exchange.github.io/docs/v5/websocket/public/full-ob)
- [Open-source Bybit historical downloader](https://github.com/Anton495/bybit-data-downloader) — inspected for archive naming, JSONL packaging and practical download patterns; no code is copied.

## Download a small sample

The downloader discovers the exact available filenames from the Bybit directory
listing, chooses the deepest available file when depth is auto, streams the
archive to disk, checks ZIP CRC integrity, computes SHA-256 and atomically
renames the completed file.

    python scripts/fetch_bybit_orderbook.py \
      --symbol BTCUSDT \
      --market linear \
      --start-date 2026-08-01 \
      --end-date 2026-08-02 \
      --depth auto

The date bounds are inclusive. Spot, linear and inverse markets are separate
archive paths. Spot archives are limited to 200 levels. Do not download broad
ranges without checking disk space: daily files can be large. Raw archives
belong under data/raw and must not be committed to Git.

Each symbol directory contains:
- the downloaded .data.zip archives;
- manifest.json, with filename, depth, byte count and SHA-256 for each
  verified archive;
- download_run.json, recording the requested range and per-date status,
  including missing archive dates.

The provider does not publish a SHA-256 sidecar for these order-book archives.
The downloader therefore verifies the ZIP CRC and records its own SHA-256;
the latter identifies the downloaded bytes but is not an independent
provider-authenticated checksum.

## Same-venue linear/inverse trades

Bybit also publishes daily futures trade CSV.GZ archives under
public.bybit.com/trading. The adapter supports linear and inverse contracts
and normalizes the archive's Unix-seconds timestamp (including fractional
seconds) to integer microseconds, while preserving the raw seconds and
millisecond representation for joins. The taker side is Buy or Sell; the
adapter maps it to an aggressor sign. Optional RPI fields are retained rather
than silently filtered.

    python scripts/fetch_bybit_trades.py \
      --symbol BTCUSDT \
      --market linear \
      --start-date 2026-08-01 \
      --end-date 2026-08-02

The archive timestamp is not the same field or unit as the public REST
recent-trade API's millisecond time. Do not apply the REST API's unit to the
CSV archive. The bar builder keeps total signed size and separate RPI,
non-RPI and unknown-RPI signed-flow columns because the standard L2 book
excludes RPI orders. Historical files can have coarse whole-second timestamps, and
older files may be reverse-ordered. The loader sorts by timestamp with a
stable source-row tie-break; where timestamps are tied at coarse resolution,
the true within-second event order cannot be recovered and must not be
treated as observed.

Linear and inverse size/notional fields retain their native contract units.
Do not compare size directly across contract types without an explicit unit
conversion. RPI is optional in older files. The standard L2 book omits RPI,
so keep RPI prints identifiable when studying visible-book impact.

## Replay and sample features

    from pathlib import Path
    from alphaforge.bybit_orderbook import load_bybit_orderbook_archive

    archive = Path(
        "data/raw/bybit_orderbook/linear/BTCUSDT/"
        "2026-08-01_BTCUSDT_ob200.data.zip"
    )
    book, report = load_bybit_orderbook_archive(
        archive,
        depth_levels=20,
        sample_every_ms=1_000,
    )
    print(report)
    print(book.head())

The replayer samples the most recent valid book state at the configured
interval and preserves both the exchange-generated message timestamp (ts)
and matching-engine timestamp (cts) where available. It emits:

- best bid/ask, midpoint and quoted spread (absolute and basis points);
- top-of-book quantities and microprice;
- displayed bid/ask quantity depth at 1, 5, 10 and 20 levels;
- depth imbalance at those bands;
- update ID, cross-sequence, symbol, validity and event count per sample.

These are visible L2 quantity measures. They are not queue-position estimates,
hidden-liquidity estimates, participant labels or structural impact
coefficients. The microprice is a top-of-book size-weighted quote statistic,
not a forecast.

## Fail-closed replay rules

The replayer:
1. replaces both sides on every snapshot;
2. applies zero-size deletes and non-zero inserts/updates on deltas;
3. requires the next update ID to be exactly the prior ID plus one;
4. treats a restart delta (u=1), update-ID gap, sequence regression,
   timestamp regression, malformed level or crossed/locked book as invalid;
5. ignores subsequent deltas until a new valid full snapshot arrives;
6. retains invalid sample rows with NaN features and reports gap/reset/stale
   counts rather than silently forward-filling stale depth.

The archive reader streams JSONL from the ZIP member; it does not load the
entire uncompressed day into memory. A daily archive can still be large, so
sampling is enabled by default.

## Research implications and limits

This enables data-gated questions about visible spread, depth imbalance,
depth withdrawal/replenishment and short-horizon liquidity conditions. It
does not by itself establish an executable strategy. Before testing H05,
H08 or H13, define the sampling clock, target horizon, cost assumptions and
full comparison family in advance.

Do not merge Bybit book data with Binance trades and treat them as one venue.
A same-venue Bybit linear/inverse trade adapter is now available. The
microstructure-panel builder uses a backward as-of join on matching-engine
timestamps where available, falling back to the order-book message timestamp
for snapshot samples. It retains invalid book samples, enforces monotonic
alignment time, and applies an explicit maximum staleness tolerance.

    python scripts/build_bybit_microstructure_panel.py \
      --trade-archive data/raw/bybit_trades/linear/BTCUSDT/BTCUSDT2026-08-01.csv.gz \
      --book-archive data/raw/bybit_orderbook/linear/BTCUSDT/2026-08-01_BTCUSDT_ob200.data.zip \
      --bar-seconds 1 \
      --book-sample-ms 1000 \
      --depth-levels 20 \
      --tolerance-ms 1000

Install the data extra for Parquet output. The builder writes a Parquet panel
and JSON report containing both source SHA-256 hashes, row counts, replay
diagnostics and join coverage. This is a reproducible measurement panel, not
a backtest or an alpha result. Cross-venue combinations must still be framed
explicitly as cross-venue research and account for asynchronous clocks and
venue-specific liquidity.

The archive's standard L2 feed omits RPI orders and aggregates displayed
quantity by price. It does not reveal individual order IDs, queue priority,
hidden liquidity or participant identity. A 200/500-level snapshot also does
not reveal depth outside the published range. The data therefore supports
visible-depth measurement, not full market-by-order reconstruction.


## Multi-day continuous panel construction

The single-day builder is useful for inspecting one archive pair. For a
multi-day H25 run, use the dataset builder with one trade archive and its
matching order-book archive per UTC date:

```bash
python scripts/build_bybit_microstructure_dataset.py \
  --trade-archive data/raw/bybit_trades/linear/BTCUSDT/BTCUSDT2026-08-01.csv.gz \
  --book-archive data/raw/bybit_orderbook/linear/BTCUSDT/2026-08-01_BTCUSDT_ob500.data.zip \
  --trade-archive data/raw/bybit_trades/linear/BTCUSDT/BTCUSDT2026-08-02.csv.gz \
  --book-archive data/raw/bybit_orderbook/linear/BTCUSDT/2026-08-02_BTCUSDT_ob500.data.zip \
  --bar-seconds 1 --book-sample-ms 1000 --depth-levels 100 --tolerance-ms 1000
```

Repeat the two flags in matching date order. The builder validates that each
trade/book pair belongs to the same UTC date and symbol, that dates are unique
and consecutive, and that the requested book depth covers all H25 shells. It
combines raw trades before bar aggregation, regularizes the complete
multi-day decision-time grid, replays each day's order book independently
from its daily snapshot, and performs one backward as-of join over the
combined book samples. It writes a Parquet panel and a JSON provenance report
with per-day source hashes, replay diagnostics, coverage and join statistics.

Non-consecutive dates are rejected rather than silently filling a long
unobserved gap with synthetic zero-trade bars. Build separate panels for
disjoint date ranges. The generated panel can then be passed to
`scripts/run_h25_depth_shells.py`; see [the H25 protocol](EXPERIMENT_H25_DEPTH_SHELLS.md).

For downloaded date ranges, archive paths can be discovered automatically
from the download directories instead of repeating every path:

```bash
python scripts/build_bybit_microstructure_from_dirs.py \
  --trade-dir data/raw/bybit_trades/linear/BTCUSDT \
  --book-dir data/raw/bybit_orderbook/linear/BTCUSDT \
  --symbol BTCUSDT \
  --start-date 2026-08-01 --end-date 2026-08-14 \
  --book-depth auto \
  --bar-seconds 1 --book-sample-ms 1000 \
  --depth-levels 100 --tolerance-ms 1000
```

The directory-driven path matches exact symbol/date filename patterns,
selects the deepest available book archive per date by default, and fails
closed if either archive is missing for any requested date. It never silently
builds a shorter or discontinuous sample. Use `--book-depth 500` to require
500-level archives on every requested date.

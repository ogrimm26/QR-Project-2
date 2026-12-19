# Public data adapters

ALPHAFORGE supports free public-data ingestion for macroeconomic and market
research. The adapters return tidy tables plus provenance metadata.

## FRED and ALFRED

Set a free FRED API key in the environment:

    export FRED_API_KEY="your-key"

Example:

    from alphaforge.public_data import fetch_fred_series
    macro, provenance = fetch_fred_series(
        ["DGS10", "DGS2", "CPIAUCSL", "UNRATE"],
        "2000-01-01", "2026-01-01"
    )

Pass vintage_date="2020-03-15" to request values known at that historical
vintage (ALFRED semantics). Pass all_vintages=True to retrieve the full
revision history, including realtime_start and realtime_end, with offset
pagination. Full vintage history is required to reconstruct point-in-time
features; a single vintage is only a snapshot. Missing values represented by
a dot remain NaN; no interpolation is performed.

## Yahoo Finance

    from alphaforge.public_data import fetch_yahoo_history
    prices, provenance = fetch_yahoo_history(
        ["SPY", "QQQ", "^VIX", "EURUSD=X", "BTC-USD"],
        "2015-01-01", "2026-01-01",
        interval="1d", auto_adjust=False
    )

The output is long-form with UTC timestamps, ticker, OHLC, adjusted close and
volume. The end date is exclusive. Yahoo/yfinance is a convenient research
source, not a guaranteed service-level API or exchange-grade trade feed.
Check provider terms before redistribution or commercial use.

## Provenance and research cautions

Both adapters return (dataframe, metadata). Metadata records provider, request
parameters, UTC retrieval time, row/column counts and a SHA-256 hash of the
returned table. A hash identifies the exact returned dataset; it does not
guarantee the provider will reproduce the same response later.

- Latest-vintage FRED history is revised history. Use ALFRED vintages for
  point-in-time macro backtests and respect actual publication timing.
- A vintage date is a data-version cutoff, not a release-time alignment.
  Never use an observation before it was published.
- Yahoo adjusted prices can reflect later corporate actions. Preserve raw and
  adjusted fields and document which one a study uses.
- Daily OHLCV does not support order-book or trade-level microstructure claims.
- Check survivorship, delistings, ticker changes, calendars, time zones,
  currency conversions, missing sessions and provider licensing.

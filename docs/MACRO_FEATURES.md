# Point-in-time macro features

The macro feature engine resolves historical FRED observations by their
ALFRED real-time vintage before computing transformations.

## Fetch the full revision history

    from alphaforge.public_data import fetch_fred_series
    vintages, provenance = fetch_fred_series(
        ["DGS10", "DGS2", "CPIAUCSL", "UNRATE"],
        "1990-01-01", "2026-12-31",
        all_vintages=True,
    )

This requests the complete available real-time history for each observation
within the requested observation window. The adapter paginates API responses
and preserves each observation's realtime_start and realtime_end. A single
vintage request is useful for snapshots, but cannot reconstruct the path of
revisions through time.

## Build the point-in-time panel

    from alphaforge.macro_features import build_macro_asof_panel
    panel = build_macro_asof_panel(
        vintages, market_dates,
        transforms=("level", "change", "yoy_pct_change"),
        spread_pairs=(("DGS10", "DGS2"), ("DGS10", "DGS3MO"), ("BAA10Y", "AAA10Y")),
    )

For every decision date, the engine:
1. Excludes observations whose realtime_start is on or after the decision date.
2. Selects the latest revision of each observation period that was already
   available.
3. Selects the latest released observation for each series.
4. Computes changes from that vintage-consistent history.

The strict same-day exclusion is intentional. FRED vintage dates are dates,
not intraday publication timestamps. Without a release-time feed, allowing a
same-day macro value into a daily close decision could introduce look-ahead.
This is conservative and may add one calendar day of latency.

## Attach market targets

    from alphaforge.macro_features import build_macro_market_panel
    panel = build_macro_market_panel(vintages, market_bars, horizon=1)

The output includes market close and a separate forward log-return target.
Feature and target columns remain distinct. The final rows naturally have
missing forward targets and should be excluded only at model-fit time.

## Important limits

- Use all_vintages=True; latest-vintage downloads alone are insufficient
  to reconstruct historical revisions.
- A vintage date is not an intraday release timestamp.
- The default year-over-year transformation assumes 12 observations per year;
  use it only for monthly series. For quarterly series, use a custom lag.
- Do not interpolate macro releases forward before applying the as-of logic.
- Align market dates to the relevant exchange session and decision timestamp.
- This engine builds a point-in-time feature panel; it does not itself prove
  predictive value. Use chronological OOS tests, a frozen hypothesis family,
  transaction costs and a final untouched holdout.


The default spread features include the 10-year minus 2-year Treasury
slope, 10-year minus 3-month Treasury slope, and BAA minus AAA corporate
yield spread. These are distinct economic channels; do not interpret them as
interchangeable or select the best spread on the final holdout.


For mixed-frequency datasets, pass a dictionary of observation lags rather
than one global lag. The dashboard uses 252 observations for business-daily
yield series and 12 observations for monthly CPI, unemployment and policy-rate
series. This keeps the year-over-year transform tied to the source frequency.

The dashboard exposes daily, weekly, monthly and quarterly series-ID groups
for this mapping (252, 52, 12 and 4 observations respectively). If a series
is not assigned to a group, the builder defaults to 12 observations; classify
custom series explicitly before interpreting its annualised change feature.

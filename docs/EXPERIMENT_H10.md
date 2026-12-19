# H10 — State-transition discontinuity

## Research question

Does the transition between market states carry information beyond the state currently occupied?

A state label can describe the current volatility/flow environment, but a transition may capture a change in participant behaviour or delayed adaptation. H10 compares a price-only baseline, state-level features, and state-transition features. The central incremental test is whether transitions improve genuinely out-of-sample forecasts beyond state levels.

## State construction

Three causal state variables are computed from trade bars:
- realised volatility;
- absolute trade-bar OFI;
- trade-sign entropy.

Each is standardised against a trailing rolling mean and standard deviation. A binary high/low bit is assigned according to whether the current value exceeds its trailing mean. The three bits form an eight-state categorical market label.

Transition features include:
- state transition indicator;
- Hamming distance between consecutive three-bit states;
- age of the current state;
- transition surprise, scaled by the historical transition rate estimated using past observations only.

The current bar participates in its own trailing state normalisation, but no future observations are used. State labels are descriptive online partitions, not latent regimes estimated with a full-sample HMM.

## Experiment

Three Ridge model families are compared with expanding walk-forward folds:
1. Momentum/volatility baseline.
2. State-level z-scores and current state label.
3. State levels plus transition indicator, transition distance, state age and transition surprise.

The forward return label is embargoed by its horizon. Preprocessing is fitted separately inside each training fold. Reported diagnostics include pooled OOS Spearman IC, directional accuracy, circular-shift p-values and BH-adjusted q-values.

## Interpretation and limitations

The three-bit state definition is intentionally transparent and is not claimed to be optimal. Rolling standardisation can be unstable when a feature has little variation. State thresholds and window lengths must be sensitivity-tested, and state counts should be inspected for imbalance.

A positive result must survive alternate state definitions, windows, bar widths, assets and time periods; block-bootstrap uncertainty; broader multiple-testing correction; and realistic execution costs. Trade-bar OFI is not quote-based OFI, and event-time bars are not fixed clock-time observations. No empirical conclusion is claimed until real data is evaluated.

# Research trial registry

## Purpose

The experiment ledger previously recorded configurations and metrics after a
run. That is useful provenance, but it cannot reveal a variant that failed,
was abandoned, or was discarded before registration. The trial registry
records the intended experiment before execution and preserves its lifecycle.

## Pre-register one exact variant

In the dashboard's **Experiment ledger** section, open **Pre-register a
research variant before running it**. Record:

- hypothesis ID;
- a prospective family ID, shared only by variants that belong to the same
  planned search family;
- exact configuration JSON, including data source/fingerprint, universe,
  sample, horizon, feature set, model, hyperparameters, filters and random seed;
- rationale and primary metric;
- expected direction.

Each registration creates a distinct trial ID, even if its configuration is
identical to another trial. This preserves attempted repetitions rather than
silently deduplicating them.

## Lifecycle

Append events as work proceeds:

1. `preregistered` is written automatically.
2. Append `started` immediately before running the exact frozen configuration.
3. Register the resulting run against that trial. The ledger verifies exact
   configuration identity, timestamps and the latest `started` event.
4. If the attempt cannot be completed, append `failed`, `abandoned` or
   `excluded`, with a reason. Do not delete it or overwrite the specification.

Events and trial specifications are append-only. A changed configuration is
a new trial, not an edit to the old one.

The dashboard retains historical runs that have no matching preregistration,
but labels them `exploratory_unregistered`. They remain visible in the global
ledger view and are not misrepresented as members of a pre-registered family.

## Search-history summary

The Python API `alphaforge.experiment_ledger.trial_search_summary(path)`
provides an all-history summary independent of the most-recent-runs dashboard
view. It reports registered trial counts by family, latest lifecycle states,
all event counts, linked run counts and historical runs without a registered
trial. Failed, abandoned and excluded trials remain part of the attempt count.
This is an audit summary, not a way to recover experiments that were never
entered into the ledger.

## Multiplicity

The ledger recomputes:

- **Global BH and BY:** all nested `p_value` and `shift_test_p` fields from
  every registered run, including regime-conditional and forecast-loss tests
  as well as historical unregistered runs;
- **Family BH and BY:** the same p-value set grouped by the family ID of the
  exact linked trial. Unlinked historical runs are placed in
  `legacy-unregistered`. BY is the more conservative FDR sensitivity under
  arbitrary dependence, assuming valid marginal p-values.

These are transparent ledger-level views, not proof that all researcher
degrees of freedom have been captured. A family can only support confirmatory
interpretation when its full search space and membership were frozen before
results were observed. Use the separate immutable confirmatory family manifest
(`alphaforge.research_registry`) for that stronger claim. The confirmatory
registration path verifies that the family manifest predates the trial, the
trial belongs to the same family, and its primary metric matches the manifest's
frozen primary endpoint. The dashboard exposes immutable manifest registration
under **Register a confirmatory research family**. Adding a trial to a
family after inspecting earlier results changes the family and must be
disclosed; the q-values are recomputed accordingly.

## Limitations

- The `started` event is an auditable user assertion; the dashboard cannot
  cryptographically prove when an external or local computation actually began.
- The ledger only sees experiments entered into it. It cannot recover
  unregistered trials from prior work or experiments conducted elsewhere.
- BH controls the false-discovery rate under its assumptions; dependence and
  adaptive search can require stronger procedures or a genuinely untouched
  holdout.
- A failed trial contributes to the attempted-search record, but without a
  valid test statistic it cannot contribute a p-value to BH.

Do not interpret a small q-value as evidence of economic profitability. OOS
stability, execution costs, capacity and independent confirmation remain
necessary.

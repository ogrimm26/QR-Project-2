# Open-source methodology review and ALPHAFORGE adaptation plan

Reviewed: 2026-12-19  
Target: ALPHAFORGE / QR-Project-2

## Executive decision

ALPHAFORGE already has a distinctive research thesis: whether interactions among order-flow information, liquidity resilience, volatility state and event clustering contain predictive information beyond conventional price/volume signals. Its existing foundations include chronological expanding-window evaluation, fold-local preprocessing, pre-test label purging, paired moving-block bootstrap comparisons, circular-shift diagnostics, BH adjustment, a shared execution simulator, a run ledger and explicit data-capability limits.

The next improvement is not another large factor library or a wholesale framework rewrite. The main gap is programme-level selection control: repeated human or automated iteration can select a lucky hypothesis, parameterisation, asset, horizon or regime. We need a strict boundary between exploration, model selection, confirmation and economic validation.

Recommended adoption order:

1. RD-Agent (Q): research → implementation → feedback as a disciplined hypothesis-development loop.
2. Qlib: explicit data-handler and feature-pipeline contracts plus experiment configuration discipline.
3. QuantFactor and quantlab: PIT invariants, reproducible run artifacts and separation of prediction from portfolio/execution outcomes.
4. ml-quant-trading: mask-aware panel evaluation and public-data reality checks.
5. Alphalens, Zipline Reloaded and vectorbt: selective methodological references, not core dependencies.

No external repository's reported performance is evidence that an ALPHAFORGE hypothesis works.

## 1. Public repository review

### Microsoft Qlib
Repository: https://github.com/microsoft/qlib  
License metadata: MIT.

Useful methods: consistent data layer, declarative feature/label definitions, model workflows, experiment records, and separation of data processing, model training and backtesting.

ALPHAFORGE adaptation:
- Define a canonical observation contract: instrument, event time, availability time, venue, frequency, source, units and data-quality flags.
- Every feature family declares its minimum data tier and information-availability rule.
- Keep feature construction separate from target construction and evaluation.
- Store exact data fingerprints and feature/configuration versions with every run.

Do not import Qlib's entire market-data infrastructure or equity-oriented assumptions. ALPHAFORGE's event-time crypto research has different clocks, sessions and feed semantics.

### Microsoft RD-Agent (Q)
Repository: https://github.com/microsoft/RD-Agent  
Paper: R&D-Agent-Quant: A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization, NeurIPS 2025. https://openreview.net/pdf/b552ab06d347a31887bbd9310d0e372405a60755.pdf  
License metadata: MIT.

The paper separates research-direction generation from implementation, then feeds measured outcomes back into the next research decision. This is valuable because ALPHAFORGE has expanded across many mechanisms; new hypotheses should arise from observed evidence rather than being appended as unrelated breadth.

Adaptation:
- Every new hypothesis identifies a parent observation, mechanism, competing explanation and discriminating test.
- Implementation follows a frozen protocol, not the observed result.
- Feedback chooses the next research question, not the best-looking parameter set.
- Prioritise using expected information gain, data readiness, novelty, falsifiability and implementation leverage.
- Keep a human approval gate before registering a confirmatory family or changing a protocol.

Do not import autonomous code generation or a multi-agent framework as a prerequisite. The valuable contribution is the loop and its audit trail. Adaptive bandit allocation can itself create selection bias unless all arms, outcomes and allocation decisions are recorded.

### QuantFactor
Repository: https://github.com/dikshadamahe/quant-factor-backtest  
License metadata: MIT.

Its stated focus is PIT correctness, look-ahead prevention, transaction costs, walk-forward validation, multiple-testing correction and regime decomposition. These are aligned with ALPHAFORGE, but the scientific audit identifies a critical distinction: BH over registered runs is not programme-wide correction when unregistered trials, manual searches or discarded variants are missing.

Adaptation:
- Register the family before execution: hypotheses, assets, horizons, feature variants, model classes, regime cuts and primary endpoint.
- Preserve every attempted configuration, including failures and nulls.
- Separate exploratory results from confirmatory results.
- Use BH for an explicitly defined exploratory FDR family; use Reality Check / SPA-style comparisons when selecting among many candidate strategies.

README claims are not code audits. Verify actual timestamp, universe and label construction before relying on any implementation.

### quantlab
Repository: https://github.com/ZhaorongDai/quantlab  
License metadata: MIT.

Useful methods: common panel contract, run directories retaining configuration/data fingerprints/code version, and separation of factor analysis, cross-validation, portfolio construction and backtest outcomes.

Adaptation:
- Each run artifact contains frozen config, git SHA, environment versions, data fingerprints, feature schema, split timestamps, predictions, targets, per-fold metrics, diagnostics and execution assumptions.
- Make each run rebuildable from its manifest.
- Store OOS predictions as first-class outputs and pass those exact predictions to the common execution simulator.
- Report three layers separately: predictive value, portfolio value and execution-adjusted value.

Do not introduce xarray/Zarr until current data volume demonstrates a need. Typed schemas and Parquet artifacts are sufficient initially.

### ml-quant-trading
Repository: https://github.com/initial-d/ml-quant-trading  
Public repository; GitHub repository metadata advertises MIT.

Useful methods: mask-aware factor computation, broad factor catalogue, bias-correction diagnostics, public-data demos, vectorised backtesting, tests and benchmark/reality-check documentation.

Adaptation:
- Add explicit validity masks to panel feature/target interfaces when multi-asset panel studies are introduced.
- Report coverage and effective sample size beside every cross-sectional metric.
- Include simple baselines and public-data reproductions before complex ML.
- Treat factor breadth as candidate generation, never evidence of discovery.

Do not import the full 213-factor catalogue or rely on its reported performance without reproducing it on ALPHAFORGE data and costs.

### Alphalens
Repository: https://github.com/quantopian/alphalens  
License metadata: Apache-2.0; original repository is old, so assess maintenance and compatibility before adopting code.

Useful diagnostics: forward-return alignment, quantile spreads, rank IC, turnover and subgroup/event breakdowns.

Adaptation:
- Add monotonicity and quantile-spread diagnostics to genuinely cross-sectional studies.
- Report IC decay by horizon and turnover alongside IC.
- Keep time-series trade-flow hypotheses on their own metrics; do not force a cross-sectional template onto a single instrument.

### Zipline Reloaded
Repository: https://github.com/stefan-jansen/zipline-reloaded  
License metadata: Apache-2.0.

Useful concepts: trading-calendar-aware event-driven simulation, explicit order lifecycle and slippage/commission abstractions.

Adaptation:
- Separate signal generation from order/execution state.
- Progressively model order intent, delay, fill probability, partial fills and inventory rather than treating every bar position change as an instantaneous fill.

Do not import the full equity event engine yet. First calibrate and validate the existing bar-level simulator against real venue data.

### vectorbt
Repository: https://github.com/polakowo/vectorbt  
Current GitHub license metadata is not a clear standard SPDX license; check the exact edition and terms before copying or depending on code.

Useful concepts: fast vectorised evaluation, parameter sweeps and visual diagnostics.

Adaptation:
- Use vectorisation for pre-registered sensitivity grids: costs, thresholds, horizons and bootstrap block lengths.
- Preserve the complete grid and apply selection-bias controls to the entire search.

Do not use faster search simply to generate more candidates. Faster search increases the multiple-testing burden.

## 2. The methodological gap: selection-aware evidence

The current scientific audit identifies four programme-level weaknesses:

1. The ledger cannot correct for trials that were never registered.
2. A universal family definition across hypotheses, universes, horizons and model searches is not yet established.
3. Circular-shift nulls rely on approximate stationarity and do not resolve all dependence.
4. The programme needs a final untouched holdout for the complete frozen research specification.

These are not documentation details. They determine whether a good-looking result is an independent discovery or a selected winner.

### Evidence hierarchy

| Stage | Permitted activity | Claim permitted |
|---|---|---|
| E0 — idea | Literature review, mechanism map, exploratory plots | Plausible research question |
| E1 — development | Feature debugging, synthetic tests, exploratory data | Implementation behaves as intended |
| E2 — discovery | Registered walk-forward experiments, full variant ledger, nulls and robustness | Preliminary predictive evidence |
| E3 — confirmation | Frozen specification, untouched later time block, prespecified endpoint and family | Replicated OOS evidence |
| E4 — economic validation | OOS predictions through calibrated costs, capacity, delay and venue constraints | Net tradability under stated assumptions |
| E5 — monitoring | Forward/paper observations and drift checks | Evidence of ongoing stability, not a guarantee |

A hypothesis must not jump from E2 to E4 because it has a high IC or attractive gross Sharpe.

### Required selection controls

- Pre-registration: assign a family ID before running candidates. List hypotheses, variants, assets, horizons, feature sets, models, regime definitions and primary endpoint.
- Complete trial accounting: retain failed runs, invalid data, negative results and abandoned variants. Record exclusions; never silently delete them.
- Nested selection: tuning, feature selection, symbolic search, donor selection and model choice occur inside each outer fold's training data. The outer fold is evaluation only.
- Final holdout: freeze the complete pipeline and evaluate once on a later period not used for choosing hypotheses or parameters. Any subsequent change consumes that holdout.
- Selection-adjusted metrics: add Deflated Sharpe Ratio and Probability of Backtest Overfitting diagnostics for strategy-selection exercises; consider White's Reality Check or Hansen's SPA for a declared family of candidate strategies.
- Dependence-aware uncertainty: continue paired moving-block bootstrap for matched OOS comparisons, publish block-length sensitivity, and resample dates jointly across assets for panel work.
- Economic gating: report net results under a predeclared conservative cost case and a cost-stress grid. Never promote on gross returns alone.

These methods answer different questions. DSR adjusts Sharpe interpretation for selection and non-normality assumptions; PBO estimates selection instability under a particular resampling design; SPA/Reality Check tests whether the best candidate beats a benchmark after data snooping. None repairs leakage, bad data, unrecorded search or an invalid cost model.

### Multiple-testing family design

Use explicit families rather than one opaque programme-wide p-value:
- Mechanism family: one hypothesis, fixed universe, primary horizon and primary feature specification.
- Specification family: all permitted variants of a mechanism.
- Programme family: all hypotheses promoted to confirmatory status during a defined research cycle.

Report raw and adjusted p-values, number of tests, family definition, correction method and assumptions. BH is useful for exploratory FDR control; it is not a universal remedy for adaptive search or dependence. Use stronger family-wise methods when making formal winner-selection claims.

## 3. ALPHAFORGE research regimen

The goal is more information gained per cycle, not more hypotheses per week.

### Weekly cycle

Monday — question selection:
- Review positive, null and failed results from the prior cycle.
- Select at most one primary mechanism and one tightly linked follow-up.
- Write the mechanism, competing explanations and falsifying observation.
- Record data readiness and the strongest claim the available data can support.

Tuesday — protocol freeze:
- Define decision timestamp, feature availability, target horizon, sample, baseline, primary metric, null, folds, costs and family ID.
- Specify all model, feature and threshold variants before running.
- Define what result would change the research decision.

Wednesday — implementation and unit validation:
- Test timestamp alignment, invariance, synthetic edge cases, missingness and leakage boundaries.
- Run simple baselines before nonlinear models.
- Inspect feature distributions and coverage without examining confirmatory outcomes.

Thursday — registered evaluation:
- Execute all registered variants.
- Store predictions, fold results and provenance.
- Run null, placebo, stability, block-length and regime diagnostics.
- If a bug is found after inspecting results, invalidate and rerun the affected family under a recorded protocol revision.

Friday — interpretation:
- Compare incremental performance against the named baseline on matched timestamps.
- Separate statistical evidence, economic evidence and data limitations.
- Promote, revise, park or reject the hypothesis.
- Derive the next question from the evidence.

### Transparent research-priority heuristic

priority = 0.30 × expected information gain  
+ 0.25 × mechanism novelty  
+ 0.20 × data readiness  
+ 0.15 × falsifiability  
+ 0.10 × implementation leverage

Score each component from 0 to 1 and record the rationale. This is a work-allocation heuristic, not a statistical estimate or expected-return forecast. It cannot bypass the evidence hierarchy.

### Promotion and rejection

- Promote to confirmation when direction is stable across outer folds, paired incremental OOS performance is positive, null/placebo tests do not reproduce the effect, no single fold or asset dominates, and the result survives predeclared cost stress.
- Revise when the mechanism is plausible but the proxy is weak, coverage is inadequate or the effect is isolated to an unplanned regime.
- Park as data-gated when the necessary measurement is unavailable. Do not replace order-book depth, queue replenishment or classified message flow with OHLCV/aggTrades proxies and retain the stronger claim.
- Reject when the effect disappears against a simple baseline, fails timestamp checks, is driven by one event/fold or cannot survive realistic costs.
- Retire repeated adequately powered failures unless new mechanism or data justifies another variant. Preserve the record.

## 4. Concrete implementation backlog

### P0 — Research registry and family manifest
Create a machine-readable manifest with family ID, hypothesis IDs, registration time, protocol version, instruments, venues, sample dates, frequency, data tier, target/horizon, label-overlap policy, features, transformations, models, permitted parameter grid, split/embargo design, primary endpoint, null/placebo tests, bootstrap design, correction method, cost scenario and promotion/rejection thresholds.

The ledger should reject a confirmatory run without a manifest. Exploratory runs may execute but must be labelled and excluded from confirmatory claims.

### P1 — Rebuildable experiment artifact
Save a deterministic artifact directory containing manifest/config hash, git SHA, environment versions, data fingerprints, feature schema, train/test timestamps, OOS predictions, aligned targets, per-fold and pooled metrics, null/placebo/stability/cost diagnostics, machine-readable summary and human interpretation.

A rebuild command should verify the manifest and data fingerprints before rerunning. Artifacts must not depend on a local Streamlit session or one SQLite database.

### P2 — Selection-bias diagnostics
Implement and test:
- Deflated Sharpe Ratio with explicit assumptions and trial count.
- Probability of Backtest Overfitting using combinatorially symmetric cross-validation only where its split assumptions are defensible.
- Reality Check / SPA comparison for a declared candidate family.

Keep these diagnostics separate. None repairs leakage or unrecorded search.

### P3 — Panel-safe inference
For cross-asset experiments, add date-block resampling that preserves the cross-section on each sampled date. Report dates, assets, valid observations and coverage. Correlated assets are not independent replications.

### P4 — Execution realism
Extend in stages: decision/submission/fill timestamps; delay and stale-signal handling; partial fills/fill probability; inventory and exposure constraints; venue-specific fees, spread and funding; calibration against observed trade/quote data. Do not claim queue-aware execution without order-book events and explicit queue-position assumptions.

### P5 — Workstation
Add views for evidence stage/data readiness, family completeness/unregistered trials, OOS fold consistency, paired baseline differences, null/placebo outcomes, cost sensitivity, data coverage/provenance and promotion/rejection history. The dashboard should make weak evidence obvious, not merely make positive results attractive.

## 4A. Implementation status (2026-12-19)

The first implementation pass has landed:

- **P0 family registration:** `alphaforge/research_registry.py` validates and hashes immutable confirmatory family manifests. The dashboard accepts a JSON manifest and stores it under `data/research_families/`.
- **Exact trial accounting:** the append-only SQLite ledger records preregistered variants and lifecycle events. Confirmatory run registration requires a matching immutable family manifest, exact preregistered configuration, a prior `started` event and chronological registration timestamps.
- **Evidence labelling:** ordinary ledger registrations default to `exploratory`; confirmatory status is explicit.
- **P1 artifact bundles:** `alphaforge/artifact_store.py` writes config, provenance, OOS predictions and metrics into a non-overwriting directory with SHA-256 verification. It accepts iterable prediction rows and DataFrames.
- **Dashboard:** family registration, trial pre-registration and lifecycle events are exposed in the experiment ledger section.

**Not yet complete:** the artifact writer is not yet wired into every experiment registration action; P2 now includes a tested probabilistic/Deflated Sharpe implementation; PBO/Reality Check/SPA remain unimplemented; the complete family manifest is not yet automatically enforced against every experiment's actual feature/model/split choices. A registered manifest is an auditable declaration, not proof that the implementation obeyed it.

## 5. What not to copy

- Do not import factor catalogues as a shortcut to novelty.
- Do not add deep learning or reinforcement learning until simpler baselines are beaten on a frozen OOS design.
- Do not use random train/test splits for market time series.
- Do not present synthetic data as market evidence.
- Do not call trade-based impact a direct order-book impact estimate.
- Do not call threshold states an HMM or a decayed event count a fitted Hawkes process.
- Do not treat another repository's README, paper headline or benchmark return as independent validation.
- Do not copy code from repositories with unclear or incompatible licenses. Prefer method-level adaptation unless code reuse is license-cleared.

## 6. Source register

| Project | Public repository | License metadata | ALPHAFORGE use |
|---|---|---|---|
| Qlib | https://github.com/microsoft/qlib | MIT | Data/feature contracts and experiment architecture |
| RD-Agent | https://github.com/microsoft/RD-Agent | MIT | Research → development → feedback loop |
| QuantFactor | https://github.com/dikshadamahe/quant-factor-backtest | MIT | PIT and factor-evaluation checklist |
| quantlab | https://github.com/ZhaorongDai/quantlab | MIT | Rebuildable run artifacts and stage separation |
| ml-quant-trading | https://github.com/initial-d/ml-quant-trading | MIT (repository metadata) | Mask-aware panel handling and public-data checks |
| Alphalens | https://github.com/quantopian/alphalens | Apache-2.0 | Cross-sectional factor diagnostics |
| Zipline Reloaded | https://github.com/stefan-jansen/zipline-reloaded | Apache-2.0 | Event-driven execution concepts |
| vectorbt | https://github.com/polakowo/vectorbt | No clear standard SPDX license in current metadata | Sensitivity-grid ideas only; verify edition/license |

Repository metadata and READMEs are discovery evidence, not code audits. Before copying implementation, inspect exact source, license headers, dependencies, maintenance and tests. These methods are selected because they address identified ALPHAFORGE gaps; they are not endorsements of the repositories' empirical claims.

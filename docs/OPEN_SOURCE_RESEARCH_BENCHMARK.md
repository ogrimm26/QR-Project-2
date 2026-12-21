# Open-source research benchmark and integration decisions

Reviewed 19 December 2026. This is a design review, not a claim that external
repositories' published performance is independently reproduced here.

## Repositories worth learning from

| Repository | What it contributes | ALPHAFORGE decision |
|---|---|---|
| [Microsoft Qlib](https://github.com/microsoft/qlib) | End-to-end quant research workflow: data handling, expression factors, model training, backtesting, portfolio and execution components. | Keep ALPHAFORGE's microstructure thesis; borrow the separation of data, features, models, evaluation and execution. Avoid adopting Qlib's full data stack before we have a comparable point-in-time universe. |
| [Microsoft RD-Agent](https://github.com/microsoft/RD-Agent) | Iterative research loop: read papers, formulate factor/model ideas, implement, evaluate, and use feedback to evolve the next experiment. RD-Agent(Q) explicitly co-optimises factors and models. | Introduce a controlled idea-to-test workflow, but require human approval, registered hypotheses, fixed evaluation contracts and a complete failed-trial ledger. Never let an agent silently promote a strategy based on its own in-sample score. |
| [purgedcv](https://github.com/eslazarev/purged-cross-validation) | Purging, embargo, walk-forward and combinatorial purged CV; PSR/DSR and track-record diagnostics. The repository declares an MIT licence. | Add standalone selection-bias diagnostics first. Consider CPCV only after each experiment exposes event/label intervals so overlapping outcomes can be purged correctly. |
| [Keystone](https://github.com/pancakes9798/Keystone) | Research programme built around pre-registration, locked holdouts, PBO/CSCV, DSR and an explicit kill-log. | Adopt the research governance: register before evaluation, preserve null/failed results, count the search family, reserve a final holdout and publish negative outcomes. |
| [ml-quant-trading](https://github.com/initial-d/ml-quant-trading) | Broad factor library, bias correction, portfolio optimisation, vectorised backtesting, reproducible synthetic/public-data demos and benchmark comparisons. | Borrow benchmark discipline and the separation between factor construction, portfolio construction and evaluation. Do not add hundreds of factors before data quality and multiple-testing control are mature. |
| [vectorbt](https://github.com/polakowo/vectorbt) | Vectorised portfolio research, fast parameter exploration and interactive diagnostics. Its core repository uses Apache 2.0 with Commons Clause (fair-code), not a conventional permissive open-source licence. | Use as a reference for visual and computational ergonomics; do not copy code or make it a dependency without a licence/business-use review. Keep the current transparent execution simulator as the reference implementation. |
| [quant-factor-research](https://github.com/phdech04/quant-factor-research) | Small, focused empirical asset-pricing project with Fama–MacBeth, Newey–West HAC and GRS tests. | Useful reference for a future daily cross-sectional branch, but not a direct fit for trade-event microstructure studies. |

## Implemented in this change

The current `alphaforge.selection_bias` module on `main` provides:

- **PSR:** a per-period Sharpe probability with sample skewness, kurtosis, sample size and explicit annualised reporting fields.
- **DSR:** a selection-adjusted PSR benchmarked against the expected maximum of the supplied comparable trial-Sharpe population. The complete trial list should include unsuccessful and discarded variants.
- **PBO/CSCV:** complementary half-block partitions, average OOS ranks and rank logits, with configurable Sharpe or mean-return scoring.
- **White's Reality Check:** a joint-null, stationary-bootstrap test of the best mean excess return across a submitted strategy family.

These diagnostics complement chronological walk-forward tests and the append-only run ledger. They do not establish alpha, remove all selection bias, or replace a final untouched chronological holdout.

## Interpretation and constraints

1. **Effective trial count matters.** Parameter combinations are correlated. n_trials must be an explicit, defensible effective count; using the raw grid size can overstate the penalty, while using one trial after extensive experimentation understates it.
2. **DSR is not a magic correction.** The expected-maximum approximation assumes a model for the cross-trial Sharpe distribution. Record the assumed cross-trial Sharpe volatility and trial count with each result.
3. **PBO is not chronological deployment simulation.** CSCV deliberately recombines contiguous slices to diagnose selection instability. Use it alongside, never instead of, chronological walk-forward and a final holdout.
4. **Purge label overlap.** The current PBO utility accepts returns only and cannot infer event horizons. A future CPCV splitter must accept each observation's information/label interval and purge overlaps plus embargo.
5. **No data-tier inflation.** OHLCV cannot establish quoted spread, queue depth, cancellations or replenishment. Those remain gated on suitable order-book/message feeds.
6. **No blind dependency imports.** Study external designs and implement only the small, well-specified methods needed here. Check each dependency's licence and maintenance before adoption.

## Next integration steps

- Connect the DSR trial-Sharpe vector and the Reality Check strategy-family matrix to a versioned experiment report contract, retaining the full attempted family.
- Persist the complete hypothesis/configuration/search-family identity before running variants, including rejected and failed variants.
- Build event-interval-aware purged CV and CPCV path reconstruction after the label schema is standardised.
- Add a programme-level family registry and a robust family-wise test (e.g. Reality Check/SPA) for genuinely comparable candidate return streams.
- Upgrade the execution laboratory to portfolio-level constraints, borrow/funding, latency and instrument-specific cost calibration before interpreting net returns as deployable.


## 7. Alpha-generation research reviewed (21 December 2026)

The newer candidate-generation literature is relevant to QR2's H11 symbolic
discovery branch, but should not be confused with empirical validation.

- **AlphaCFG** ([repository](https://github.com/HanYang544/AlphaCFG), [paper](https://arxiv.org/abs/2601.22119), 2026) uses finite context-free grammars, syntactic and semantic constraints, bounded expression construction, grammar-guided MCTS and tree-similarity-aware candidate pools. The repository's MIT licence was inspected. QR2 should first borrow the explicit grammar metadata, complexity limits, structural deduplication and diversity tests; a neural MCTS dependency is not justified until the current finite grammar is exhausted.
- **AlphaSeek** ([paper](https://arxiv.org/abs/2608.13913), 2026) frames factor discovery as an iterative trajectory with mutation/crossover and redundancy-aware factor selection. Use its lineage and diversity ideas, while keeping candidate evaluation isolated from the discovery loop.
- **FactorEngine** ([paper](https://arxiv.org/abs/2603.16365), 2026) distinguishes revisions to factor logic from parameter optimisation and uses feedback from previous attempts. QR2 should represent these as separate preregistered trial dimensions and preserve failed variants.
- **AutoAlpha** ([repository](https://github.com/bigsuperFishfish/AutoAlpha), [paper](https://arxiv.org/abs/2002.08245)) is a useful evolutionary/quality-diversity baseline. Compare candidate generators at equal search budgets and under an identical frozen evaluation contract.
- **Microsoft RD-Agent / R&D-Agent-Quant** ([repository](https://github.com/microsoft/RD-Agent), [paper](https://arxiv.org/abs/2505.15155)) motivates a research → implementation → evaluation → feedback cycle. QR2's append-only registry and fixed evaluation protocol should constrain the loop; an agent must not change its own holdout or erase unsuccessful trials.

The implementation plan and required synthetic contracts are in
[Alpha generation and discovery validation](ALPHA_DISCOVERY_VALIDATION.md).

### Integration boundary

Candidate generation should be modular and replaceable. Finite grammar enumeration
is the reference implementation; grammar-guided search, evolutionary search and
LLM-generated proposals are challengers. Every generator must emit the same
candidate schema (expression, grammar/version, feature lineage, complexity,
seed, search-budget accounting and canonical hash) and feed the same selection,
evaluation, inference and cost gates. Search methods are compared on equal budgets,
not on the largest number of unregistered attempts.

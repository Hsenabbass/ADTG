# 6.4 — Held-out evaluation and evidence handoff

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md)

**Status:** Planned; real runs wait for the accepted 6.3 freeze. No test access, execution or results from this planning task.

**Updated:** 7 November 2026

**Contributors:** Codex (planning); assignments, independent review and acceptance pending.

**GitHub:** [#40](https://github.com/Hsenabbass/ADTG/issues/40) — open in [M6](https://github.com/Hsenabbass/ADTG/milestone/6).

**Depends on:** [6.3](06-3-Freeze-and-Review.md). Execution, aggregation and handoff are ordered tasks within this single issue.

## Goal and early preparation

Execute the frozen study and deliver honest, traceable evidence. Run/aggregation schemas and artificial checks may be drafted in 6.1A; this creates no authorization for real test access before the freeze.

## Frozen held-out runs

- [ ] Verify freeze acceptance, exact artifacts, environment and resource plan before opening real held-out events/annotations.
- [ ] Restore each selected per-seed checkpoint/preprocessing; reset dynamic state and replay warmup + training + validation with no optimization. Score all test targets chronologically with complete timestamp groups and score-before-update semantics.
- [ ] Use separate evaluator-only annotations, never model features/state. Do not refit preprocessing or parameters on validation/test, move boundaries or remove difficult/incident history.
- [ ] Save complete predictions/status/reasons, evaluation JSON, checkpoints/hashes and actual resource records. Failed/incomplete runs remain invalid for primary comparisons; preserve their artifacts and causes.
- [ ] Check score direction, exact membership, seed/configuration identities and saved metric recalculation. A timeout/numerical issue is investigated against frozen rules, not used for tuning. Any rerun is logged with cause; never replace an unfavorable valid result.
- [ ] Apply only diagnostic interventions fixed in 6.3, preserving original primary predictions. No real-test response drives new features, sampling, hyperparameters or stopping decisions.

**Execution check:** frozen runs or explicit failures/approved scoped omissions have complete provenance. Required unresolved failures block the corresponding comparison and milestone acceptance.

## Aggregation, uncertainty and handoff

- [ ] Summarize full-population pooled/per-relation AP/AUROC, counts/prevalence, shared deterministic daily top-50 metrics, apparent unmatched alerts and incident coverage. Preserve expected random-tie sensitivity separately.
- [ ] Report per-seed values and mean/sample SD for stochastic methods; deterministic baselines are labelled. Do not average scores into an undeclared ensemble.
- [ ] Run the frozen paired bootstrap on saved aligned predictions: 2,000 replicates; seven-day primary and one-/fourteen-day sensitivity blocks; same blocks across compared models/seeds; pooled metrics recomputed per replicate and paired differences averaged over seeds.
- [ ] Preserve repeated sampled days separately; keep undefined replicates without redraw and flag intervals below 95% valid. Report evaluation duration, available blocks and sparse-label/dependence limits. Incident coverage stays descriptive.
- [ ] Separate optimization, prefix replay, validation, causal inference, loading/writing/evaluation, total tuning and memory costs. State hardware/precision; throughput is not live latency.
- [ ] Distinguish no benefit, inconclusive evidence and failed implementation. Do not claim taxonomy ground truth, calibrated attack probabilities, causal effects or general statistical guarantees from these results.
- [ ] Update the main report with actual values, interval definitions, provenance, limits and recorded review/acceptance; link every comparison to the accepted freeze.
- [ ] Give M7 a claim/evidence inventory, cases and unresolved observations. Give M8 frozen commands, artifacts, environments, tolerances and source/split identities for independent reproduction of a main result and representative selected baseline on another machine.

## Mathematical definitions and scope

Let AP_proposed and AP_reference denote pooled observed-event AP for the frozen learned pair. Their paired gain is:

```math
\Delta AP=AP_{\mathrm{proposed}}-AP_{\mathrm{reference}}.
```

For S aligned stochastic seeds and bootstrap replicate b, define the reported mean paired difference:

```math
\Delta_b=\frac{1}{S}\sum_{s=1}^{S}
\left(M_{\mathrm{proposed},s}^{(b)}-M_{\mathrm{reference},s}^{(b)}\right).
```

M denotes the frozen metric recomputed over sampled day occurrences; b identifies the common sampled blocks and s the recorded seed. The central learned-pair comparison uses three seeds. Comparisons involving deterministic methods must record explicit alignment/broadcast rules; do not silently pair unrelated seeds or average scores. These summarize M3, not new experimental rules or established exact-coverage theorems.

**Done when:** required comparisons, uncertainty and costs are complete/explicitly scoped, every result traces to the freeze, required failures are resolved, and M7/M8 have usable packages. Favorable results are not required. Actual outcomes/commands/acceptance remain pending.

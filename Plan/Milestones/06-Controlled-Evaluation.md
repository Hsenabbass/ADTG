# 06 — Controlled evaluation

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Validated baselines and model from 04 + 05 | **Next review:** Set when assigned

**Goal:** determine whether explicit cross-relation learning improves detection and justifies its cost.

## Comparisons brought forward from M4 and M5

M6 evaluates implementations already prepared and checked in earlier milestones. It does not begin constructing new encoders after viewing test results.

| Comparison | Prepared in | What it tests |
|---|---|---|
| EdgeBank, adapted MIDAS-R, Isolation Forest | M4 | Pair memory, activity bursts and flat ML using causal summaries. |
| Learned temporal-graph reference (`lambda=0`) versus proposed version (`lambda>0`) | M5 | Incremental value of the cross-relation objective with the same encoder, inputs and eligible histories. This is the main hypothesis comparison. |
| M3 same-relation auxiliary control, shuffled-training control and inference disruption diagnostic | M5 | Generic auxiliary-training effects and dependence on cross-relation alignment, with M3's matching rules. Report inference disruption separately as a diagnostic. |
| Additional established learned models selected with a reason and budget in M5 | M5 | Broader comparison with stronger alternatives, potentially from the reviewed CTDG paper. Record omissions; implementing every paper model is not required. |

Use the same scored population, split membership and evaluator throughout. Match history/input access and tuning budgets where required by M3, and disclose method-specific restrictions. An additional learned baseline complements the same-encoder comparison; it does not replace it. If an adapter still needs development, return that work to M5 before its final run and preserve test isolation.

## Work

- [ ] Finalize the experiment matrix and resource budget: established baselines, reference model, proposed mechanism, and targeted ablations. Separate added information, graph structure, and the explicit learning mechanism's benefit.
- [ ] Make comparison inputs, history access, splits, and tuning effort consistent or disclose restrictions. Perform selection on development data.
- [ ] Before final testing, record selected variants/settings, metrics, repetitions, and analysis choices. Keep exploratory results distinct from final evaluation.
- [ ] Run comparisons with appropriate repetitions/uncertainty analysis and runtime/memory measurements. Preserve failed runs and explain exclusions.
- [ ] Link results to exact data, code, configuration, and checkpoint versions. Investigate failures without repeatedly tuning against final test outcomes.

**Parallel work:** divide run groups after agreeing a common configuration/results format. A reviewer checks comparability and anomalies in run outputs before aggregation.

**Done when:** the agreed comparisons are complete or their omissions are justified, and every reported result is traceable. Results need not support the hypothesis.

**Handoff:** results, uncertainty, costs, and unresolved observations for 07/08. If results trigger new development, document it and seek fresh held-out evaluation where feasible.

## Working record

- Next action: define the bounded experiment matrix from 03–05.
- M4 handoff: baseline development runs and verified bootstrap/seed-summary tools do not constitute final research comparisons. M6 owns real held-out scoring and final model/control comparisons, using M3's settled metrics, deterministic primary daily ties, three seeds and 2,000 paired day-block replicates (7-day primary; 1-/14-day sensitivities). Freeze settings/checkpoints before test access; do not refit on validation.
- Output/evidence links: —
- Decisions / open issues: exact runs follow the selected method and data.

# 06 — Controlled evaluation

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Validated baselines and model from 04 + 05 | **Next review:** Set when assigned

**Goal:** determine whether explicit cross-relation learning improves detection and justifies its cost.

## Comparisons brought forward from M4 and M5

M6 starts with benchmark preparation using development data, then selection, an explicit freeze and final evaluation. It does not construct or tune models in response to test results. M3's experimental decisions remain settled.

| Comparison | Prepared in | What it tests |
|---|---|---|
| EdgeBank, adapted MIDAS-R, Isolation Forest | M4 | Pair memory, activity bursts and flat ML using causal summaries. |
| Learned temporal-graph reference (`lambda=0`) versus proposed version (`lambda>0`) | M5 | Incremental value of the cross-relation objective with the same encoder, inputs and eligible histories. This is the main hypothesis comparison. |
| M3 same-relation auxiliary control, shuffled-training control and inference disruption diagnostic | M5 | Generic auxiliary-training effects and dependence on cross-relation alignment, with M3's matching rules. Report inference disruption separately as a diagnostic. |
| Optional additional established learned models with a reason and budget | M6.1; candidates may come from M5 | Broader comparison with stronger alternatives, potentially from the reviewed CTDG paper. Record omissions; implementing every paper model is not required. |

Use the same scored population, split membership and evaluator throughout. Match history/input access and tuning budgets where required by M3, and disclose method-specific restrictions. An additional learned baseline complements the same-encoder comparison; it does not replace it. Fix missing core model/control behavior in M5; prepare optional baseline adapters in M6.1. Both must pass readiness checks before selection/final runs.

## Ordered stages and dependencies

**M5 core delivery + M4 tools → M6.1 ready comparisons → M6.2 validation selection → M6.3 frozen choices → M6.4 held-out evaluation.**

| Stage | Required work | Ready to advance when |
|---|---|---|
| **6.1 — Prepare comparisons** | Review M4/M5 outputs. Fix the bounded comparison list, owners, search spaces, trial/compute caps and M3 controls. Include an optional additional learned baseline only with a clear question and budget; adapt/check it on development data. Verify shared schemas, causality, replay, features, score direction and evaluator behavior. | Every selected implementation passes checks; input/history restrictions and any exclusions are recorded. Optional additions cannot consume the budget reserved for required comparisons and reporting. |
| **6.2 — Select on validation** | Run the predeclared bounded search on training/full validation. Match budgets and auxiliary eligibility under M3, record all trials/costs, select settings/checkpoints using pooled validation AP, and prepare the three recorded seeds. Use the zero-positive pilot only for mechanics/resources. | Selected settings/checkpoints, actual costs, failures and deviations are recorded. Changes to implementations return to 6.1 (or M5 for core changes) and affected selection is repeated. |
| **6.3 — Freeze and review** | Record exact code, data/manifest, preprocessing, model configurations, checkpoints, seeds, evaluator, comparison list and analysis settings. A different reviewer checks comparability and readiness. | A dated freeze record is accepted before any real held-out scoring. All M3 decisions, including deterministic primary ties and uncertainty rules, are carried through. |
| **6.4 — Run final evaluation** | Restore frozen models, replay warmup + training + validation without optimization, score test and preserve complete artifacts/failures. Aggregate seeds, paired block intervals, costs and supporting checks. | Required results or justified omissions are traceable to the freeze record, ready for M7 analysis. No tuning or refitting on validation/test follows from test results. |

- [ ] 6.1 comparison list, budgets and implementation checks accepted.
- [ ] 6.2 validation selection and development records complete.
- [ ] 6.3 freeze record independently reviewed and accepted.
- [ ] 6.4 final runs, aggregation and provenance complete.

No real test scoring is allowed in 6.1–6.3. Before test access, a necessary change returns work to the affected earlier stage and produces a new freeze record. After test access, preserve the original results; any new development is exploratory and needs fresh held-out evaluation where feasible. Do not silently replace an unfavorable result.

**Parallel work:** divide implementations/checks within 6.1 and run groups within 6.2/6.4 after agreeing common records. The stage dependencies still apply. Each active stage needs one accountable owner and a different reviewer.

**Done when:** the agreed comparisons are complete or their omissions are justified, and every reported result is traceable. Results need not support the hypothesis.

**Handoff:** results, uncertainty, costs, and unresolved observations for 07/08. If results trigger new development, document it and seek fresh held-out evaluation where feasible.

## Working record

- Next action: enter 6.1 after M4 tools and the M5 core delivery are checked; prepare the bounded comparison list before selection.
- M4 handoff: baseline development runs and verified bootstrap/seed-summary tools do not constitute final research comparisons. M6 owns real held-out scoring and final model/control comparisons, using M3's settled metrics, deterministic primary daily ties, three seeds and 2,000 paired day-block replicates (7-day primary; 1-/14-day sensitivities). Freeze settings/checkpoints before test access; do not refit on validation.
- Output/evidence links: —
- Decisions / open issues: exact runs follow the selected method and data.

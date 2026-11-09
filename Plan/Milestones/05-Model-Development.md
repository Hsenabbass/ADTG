# 05 — Model foundations, implementation and readiness

**Team reading:** [Main M5 report](../../docs/milestones/05-Model-Development.md) · [5.1 working workflow](../../docs/models/05-1-Design-and-Development-Contract.md)

**Updated:** 9 November 2026. **Status:** Gates A–F owner-approved. F budgets preflight only. Implementation and experiments have not started. **Assignments:** human design owner and different reviewer unassigned; Codex prepared this local plan.

**GitHub:** [Milestone 5](https://github.com/Hsenabbass/ADTG/milestone/5), issues [#31](https://github.com/Hsenabbass/ADTG/issues/31)–[#36](https://github.com/Hsenabbass/ADTG/issues/36). Open/link status was verified on 7 November. GitHub bodies have not been synchronized to this reset; no issue is closed or recreated here.

## High-level goals

1. Establish requirements, a precise mathematical basis and justified design decisions before choosing an encoder.
2. Make S/T/C/R information, learning and interaction controllable, with overlap and diagnostic limits explicit.
3. Select a grounded, affordable model family and matched comparisons that test the current cross-relation hypothesis.
4. Implement causal retrieval/sampling/training, repeatable checkpoints and complete failure-aware outputs.
5. Deliver verified complete-development readiness, actual costs and cumulative development history to M6; favorable detection is not a gate.

## Existing foundation and decision policy

Reuse M1's research/hypothesis, M2's data findings and M4's prepared data, adapters, evaluator, provenance and guards. [M3](../../docs/milestones/03-Study-Design.md) remains the operative protocol. No new prerequisite defect is established by the reset. M4's historical completion and recorded findings are preserved.

The owner authorized reasoned reconsideration of earlier decisions on 8 November. Propose and document changes with rationale, alternatives and downstream consequences; adopt/version them explicitly and synchronize affected records/checks. Do not silently amend M3, erase M4 evidence or claim new independent approval.

The previous 5.1 architecture/settings/runtime/budget and numerical handoffs are superseded candidates. The temporary backup and Git recovery identity are in 5.1. This is a substantive planning reset, not a readability-only revision.

## Immediate workflow and gates

Follow [5.1's detailed gates](../../docs/models/05-1-Design-and-Development-Contract.md#5-work-through-decision-gates):

| Gate | Deliverable before proceeding |
|---|---|
| A — Requirements | Scientific question, operative rules, reuse and disputed decisions |
| B — S/T/C/R control | Definitions, information-flow audit, learning controls and combination/probe meanings |
| C — Retrieval/representation | Options, retained/lost information, causal arguments and expected resource costs |
| D — Architecture/objectives | Small desk-reviewed shortlist and justified starting design; bounded alternatives |
| E — Formal/experimental contract | Equations, pseudocode, claim obligations, controls, ablations and selection rules |
| F — Preflight and run limits | Local CPU/GPU timing and donor coverage, then a budget based on measurements |

Gates A–C establish the task, the 16-option comparison priorities and the retrieval policy. On 9 November the owner approved the starting architecture and objectives in D and the matched specification in E for the eight core configurations, two joint comparators and two auxiliary controls. The owner approved F’s CPU/GPU comparison and donor-coverage preflight on 9 November. The remaining runs will be costed from those results. Formal reasoning and 5.5 review continue across the gates. [Decision records](../../docs/models/05-1-Design-and-Development-Contract.md#gate-a-approved)

## Provisional issue map

Keep the existing issue identities. Relevant design work can occur in 5.1 even if implementation belongs to another issue.

| Issue | Intended package | Start dependency |
|---|---|---|
| [5.1 — Requirements and design](../../docs/models/05-1-Design-and-Development-Contract.md) | Gates A–F; eventual implementable design and budget | Active planning now |
| [5.2 — Histories and contrasts](../../docs/models/05-2-Histories-and-Contrast-Sampling.md) | Retrieval, representations, replacements and eligibility | Accepted revised contract |
| [5.3 — Reference/training](../../docs/models/05-3-Reference-Training-and-Checkpoints.md) | Reference, optimizer/controller, checkpoint replay | Revised contract; 5.2 for integration |
| [5.4 — Objective/controls](../../docs/models/05-4-Cross-Relation-Objective-and-Controls.md) | Proposed training and matched controls | Integrated histories/reference |
| [5.5 — Formal review/probes](../../docs/models/05-5-Correctness-and-Dependency-Probes.md) | Continuous reasoning, S/T/C/R coverage and correctness | Begins in 5.1; code checks alongside implementation |
| [5.6 — Readiness/handoff](../../docs/models/05-6-Pilots-and-M6-Handoff.md) | Complete runs, costs, repetition and acceptance | Verified integration and agreed run budget |

The local issue documents reflect the approved design and preflight. GitHub issue bodies still describe the earlier plan.

## Experiment and resource boundaries

The [5.1 tuning register](../../docs/models/05-1-Design-and-Development-Contract.md#tuning-register) tracks starting settings, open values and constraints. E defines configuration fields and comparison rules. F caps preflight now. Candidate sets, fit attempts, checkpoint evaluations and later compute will be set after measurement. Each implementing issue links its settings, validation rules and resolved values back to the register. M6 receives the register and cumulative trial record.

The [Gate F preflight](../../docs/models/05-1-Design-and-Development-Contract.md#gate-f-approved) has an 8-hour ceiling. Compare local CPU and Mac GPU on matched training blocks and check donor coverage. Use the measured cost to set the pilot, full-development and diagnostic budgets. Cloud GPUs remain an option subject to a separate budget and the current CERT data-use rule.

Keep the distinction between artificial correctness/capability fixtures, fixed-pilot mechanics/stability, complete full-development readiness and final M6 comparisons. The existing pilot has no positives, so AP/AUROC cannot select architectures there. Preserve complete full/pilot membership and training-only preprocessing unless an adopted amendment changes them. No real-test-guided decisions or hidden selection exposure are allowed. Record every failure, alternative and evaluated checkpoint cumulatively.

## Done before M6

This gates 6.1B integration; 6.1A independent preparation may proceed with uncertain settings left open.

- [ ] Gates A–F have reviewed decisions, actual named responsibilities and an implementable formal contract; any adopted M3 amendments and dependent records agree.
- [ ] S/T/C/R controls have defined information/learning paths and limitations. Retrained ablations, inference interventions and all 16 taxonomy rows have distinct meanings; required comparisons/probes are costed.
- [ ] Required reference/proposed/auxiliary variants share the declared information/capacity/effort controls; justified design changes are reflected in their acceptance criteria.
- [ ] Causality, label separation, whole-path replacement, feature reconstruction, loss/gradient/eligibility, missing/new-node, failure and frozen-replay checks pass.
- [ ] Required definitions, pseudocode, derivations/conditional arguments and statistical assumptions link to code/checks; optional unproved claims remain unclaimed.
- [ ] The revised agreed pilot seed/stability matrix, complete full-development readiness runs and fresh-process learned-checkpoint repetition have actual evidence. Partial/failed populations do not substitute for complete runs.
- [ ] Measured resources fit the agreed limits; provenance, configurations, commands, checkpoint identities and cumulative development exposure reach M6.
- [ ] No core correctness or full-scale feasibility defect is deferred; poor detection and unsupported claims are reported honestly.
- [ ] Main/issue records distinguish automated verification, independent review and explicit milestone acceptance.

## Later responsibilities

M6 fairly tunes all three classical baselines and learned comparisons, accounts for M4/M5 exposure, reviews/freezes and evaluates held-out data. Final statistical comparisons belong there; model-changing findings return to M5 as needed. Reconcile adopted protocol/interface changes before integrated readiness.

M7 consolidates claims/extensions. M8 owns reproduction of a frozen final main result and representative baseline on another machine. The practical-usefulness criterion and any required instructor approval remain tracked before dependent commitments.

**Next action.** Prepare the local CPU/GPU and donor-coverage preflight. [Gate F preflight](../../docs/models/05-1-Design-and-Development-Contract.md#gate-f-approved)

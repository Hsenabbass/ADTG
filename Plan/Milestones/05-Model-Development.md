# 05 — Model foundations, implementation and readiness

**Team reading:** [Main M5 report](../../docs/milestones/05-Model-Development.md) · [5.1 working workflow](../../docs/models/05-1-Design-and-Development-Contract.md)

**Updated:** 16 November 2026. **Status:** 5.1 closed by the project owner. 5.2 accepted by the project owner. 5.3 accepted by the project owner. 5.4 accepted by the project owner. 5.5 accepted by the project owner. 5.7 runtime optimization is locally verified and accepted. 5.6 completed Gate F and the bounded readiness check. The project owner accepted 5.6 and the bounded M5 scope with the recorded comparison limits. M5 is complete.

**GitHub:** [Milestone 5](https://github.com/Hsenabbass/ADTG/milestone/5), issues [#31](https://github.com/Hsenabbass/ADTG/issues/31)–[#36](https://github.com/Hsenabbass/ADTG/issues/36) and [5.7 / #41](https://github.com/Hsenabbass/ADTG/issues/41). The project owner authorized closing 5.6, 5.7 and M5 on 16 November 2026.

## High-level goals

1. Establish requirements, a precise mathematical basis and justified design decisions before choosing an encoder.
2. Make S/T/C/R information, learning and interaction controllable, with overlap and diagnostic limits explicit.
3. Select a grounded, affordable model family and matched comparisons that test the current cross-relation hypothesis.
4. Implement causal retrieval/sampling/training, repeatable checkpoints and complete failure-aware outputs.
5. Deliver verified readiness for the agreed population, measured costs and cumulative development history to M6. Detection quality is evaluated in M6.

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

## Issue map

Keep the existing issue identities. Relevant design work can occur in 5.1 even if implementation belongs to another issue.

| Issue | Intended package | Start dependency or current status |
|---|---|---|
| [5.1 — Requirements and design](../../docs/models/05-1-Design-and-Development-Contract.md) | Gates A–F; eventual implementable design and budget | Closed by the project owner |
| [5.2 — Histories and contrasts](../../docs/models/05-2-Histories-and-Contrast-Sampling.md) | Retrieval, representations, replacements and eligibility | Implemented, locally verified and accepted by the project owner |
| [5.3 — Reference/training](../../docs/models/05-3-Reference-Training-and-Checkpoints.md) | Reference, optimizer/controller, checkpoint replay | Implemented, locally verified and accepted by the project owner |
| [5.4 — Objective/controls](../../docs/models/05-4-Cross-Relation-Objective-and-Controls.md) | Proposed training and matched controls | Implemented, locally verified and accepted by the project owner |
| [5.5 — Formal review/probes](../../docs/models/05-5-Correctness-and-Dependency-Probes.md) | Continuous reasoning, S/T/C/R coverage and correctness | Integrated synthetic checks verified locally and accepted by the project owner |
| [5.6 — Readiness/handoff](../../docs/models/05-6-Pilots-and-M6-Handoff.md) | Preflight, integrated mechanics, control feasibility and handoff | Gate F and bounded readiness verified and accepted |
| [5.7 — Runtime optimization](../../docs/models/05-7-Runtime-Optimization.md) | Faster retrieval and batching, equivalence checks and measured costs | Locally verified on matched windows and a 10K-target mechanics run. Accepted by the project owner |

The execution order is **5.6 preflight → 5.7 runtime optimization and timing → 5.6 bounded readiness and acceptance → 6.1B integration**. M6 owns training-size, model-variant, hyperparameter and checkpoint selection. The M5 exit checklist reflects the accepted bounded scope.

The detailed issue records track the design, preflight evidence and planned work. GitHub issues summarize the current status and scope.

## Experiment and resource boundaries

The [5.1 tuning register](../../docs/models/05-1-Design-and-Development-Contract.md#tuning-register) tracks starting settings, open values and constraints. E defines configuration fields and comparison rules. F caps preflight now. Candidate sets, fit attempts, checkpoint evaluations and later compute will be set after measurement. Each implementing issue links its settings, validation rules and resolved values back to the register. M6 receives the register and cumulative trial record.

The [Gate F preflight](../../docs/models/05-1-Design-and-Development-Contract.md#gate-f-approved) has an 8-hour ceiling. Compare local CPU and Mac GPU on matched training blocks and check donor coverage. 5.7's timing informed the completed 5.6 bounded mechanics run. Use both sets of measurements to plan M6 training and diagnostic budgets. Cloud GPUs remain an option subject to a separate budget and the current CERT data-use rule.

Keep the distinction between artificial correctness/capability fixtures, fixed-pilot mechanics/stability, complete full-development readiness and final M6 comparisons. The existing pilot has no positives, so AP/AUROC cannot select architectures there. Preserve complete full/pilot membership and training-only preprocessing unless an adopted amendment changes them. No real-test-guided decisions or hidden selection exposure are allowed. Record every failure, alternative and evaluated checkpoint cumulatively.

## Done before M6

This gates 6.1B integration; 6.1A independent preparation may proceed with uncertain settings left open.

- [x] Gates A–F have approved decisions and an implementable formal contract. M3 remains in force.
- [x] S/T/C/R controls have defined information and learning paths. The formal design distinguishes retrained ablations, inference interventions and all 16 taxonomy rows. Larger comparison budgets carry into M6.
- [x] The reference and proposed readiness fits shared initialization, event contrasts and optimizer boundaries. The handoff records constraints on the auxiliary comparisons.
- [x] Causality, label separation, whole-path replacement, feature reconstruction, loss/gradient/eligibility, missing/new-node, failure and frozen-replay checks pass. [5.5 verification](../../docs/models/05-5-Correctness-and-Dependency-Probes.md) · [5.6 results](../../docs/models/05-6-Pilots-and-M6-Handoff.md#verified-results)
- [x] Required definitions, pseudocode, derivations/conditional arguments and statistical assumptions link to code/checks; optional unproved claims remain unclaimed.
- [x] The project owner accepted bounded readiness in place of the earlier pilot/full-development and repeat-fit requirements. [Matched fit and fresh-process replay](../../docs/models/05-6-Pilots-and-M6-Handoff.md#bounded-readiness-after-57)
- [x] The bounded run finished within its limits. The handoff records provenance, configurations, commands, checkpoint identities and cumulative development exposure. [M6 package](../../docs/models/05-6-Pilots-and-M6-Handoff.md#m6-entry-package)
- [x] The handoff records the disposition of strict shuffle and the two joint encoders. Reconcile any change to M3-required comparisons before selection. [Comparison limits](../../docs/models/05-6-Pilots-and-M6-Handoff.md#control-dispositions-for-approval)
- [x] Issue and milestone acceptance are recorded separately from automated verification.

## Later responsibilities

M6 fairly tunes all three classical baselines and learned comparisons, accounts for M4/M5 exposure, reviews/freezes and evaluates held-out data. Final statistical comparisons belong there; model-changing findings return to M5 as needed. Reconcile adopted protocol/interface changes before integrated readiness.

M7 consolidates claims/extensions. M8 owns reproduction of a frozen final main result and representative baseline on another machine. The practical-usefulness criterion and any required instructor approval remain tracked before dependent commitments.

**Handoff.** The [5.6 package](../../docs/models/05-6-Pilots-and-M6-Handoff.md#m6-entry-package) is accepted. M6 remains planned.

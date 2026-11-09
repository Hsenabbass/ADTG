# Milestone 5 — Model foundations, implementation and readiness

**Updated:** 9 November 2026. **Status:** Gates A–F approved by the owner. F budgets preflight only. No neural implementation, experiment or milestone acceptance. **Contributor:** Codex (planning); human owner and independent reviewer remain unassigned.

[Execution plan](../../Plan/Milestones/05-Model-Development.md) · [Open GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/5)

## Goal and reading route

M5 must deliver a justified, controllable temporal-graph anomaly model and a trustworthy implementation that M6 can evaluate fairly. We need explicit control over structural (S), temporal (T), contextual (C) and cross-relation (R) learning and their interactions. Whether separating these helps is a research question, not an established advantage.

**Start with [5.1's requirements and working workflow](../models/05-1-Design-and-Development-Contract.md).** Agree requirements → define controllability → assess retrieval/representations → choose architecture/objectives → specify mathematics/comparisons → budget and measure preflight → implement and verify. The owner approved [Gate A](../models/05-1-Design-and-Development-Contract.md#gate-a-approved) on 8 November: controllable S/T/C/R investigation, the existing event-scoring task/foundation, and bounded M5 claims. The owner also approved [Gate B](../models/05-1-Design-and-Development-Contract.md#gate-b-approved): separate S/T/C processing within each relation, learned R interaction, targeted training, joint comparison and the 16-option priority table. Its eight core configurations are prioritized; six single-aspect configurations are secondary and two no-behavioral-input cases are excluded. The anomaly taxonomy remains separate. The owner agreed to the retrieval and representation policy in C and approved the starting architecture and objectives in D on 9 November. [Gate D decision](../models/05-1-Design-and-Development-Contract.md#gate-d-approved)

## Previous work and current change

M1 supplied a provisional cross-relation hypothesis and prior-work review. M2 established the CERT session/device mapping and data limits. M3 supplies the current study protocol. M4 completed prepared data, baseline adapters, evaluator, provenance and development verification; reuse this work.

On 8 November, the owner requested a fresh 5.1. The former attention architecture, 24h/32-record policy, training settings, runtime pins and numerical budget are no longer commitments. A temporary exact copy and recoverable Git revision are recorded in 5.1. They remain candidates, with no experiments to preserve or invalidate.

The owner permits reasoned reconsideration of M3/M4 decisions. Record the disputed rule, evidence, alternatives, adoption and effects before changing the operative protocol or reusing affected artifacts. No M3 amendment or M4 defect is established by this reset; M4's historical completion stands.

## Issues and dependencies

The six existing issues remain provisional work packages; 5.1 will reassess their boundaries before implementation. GitHub bodies were not edited in this local revision and still describe the previous design stage.

| Issue | Purpose now | State |
|---|---|---|
| [5.1 / #31](../models/05-1-Design-and-Development-Contract.md) | Requirements, decision gates, eventual formal design and budget | A–F owner-approved. F budgets preflight only |
| [5.2 / #32](../models/05-2-Histories-and-Contrast-Sampling.md) | Histories, representations and training examples | Provisional; waits for revised contract |
| [5.3 / #33](../models/05-3-Reference-Training-and-Checkpoints.md) | Reference, training and checkpoint reconstruction | Provisional; waits for revised contract |
| [5.4 / #34](../models/05-4-Cross-Relation-Objective-and-Controls.md) | Objective and matched controls | Provisional; waits for reference/integrated sampling |
| [5.5 / #35](../models/05-5-Correctness-and-Dependency-Probes.md) | Continuous formal review, S/T/C/R probes and correctness | Planning starts with requirements, not after implementation |
| [5.6 / #36](../models/05-6-Pilots-and-M6-Handoff.md) | Complete readiness evidence and M6 package | Waits for integrated verified variants and revised budget |

GitHub issue numbers refer to [the repository's issues](https://github.com/Hsenabbass/ADTG/issues); open/link verification was previously recorded on 7 November, not repeated here.

## Method and mathematical responsibilities

Graph preparation maps rows to nodes and timestamped event edges. The encoder learns from their connections and permitted attributes. C fixes bounded two-hop retrieval and recent-plus-older retention. D selects a TGAT-inspired encoder with two message-passing layers, width 64 and four attention heads. Each S/T/C encoder shares weights across session and device with a relation tag and processes separate histories. The reference and proposed model share cross-attention and a scalar scoring head. The proposed training adds the binary cross-relation objective to their common event objective. Separately identifiable S/T/C processing within each relation and targeted contrasts are approved starting decisions, with a joint comparator. Gate E specifies exact equations, causal contrast sampling, block updates and matched controls. Nine synthetic checks exercise edge cases. Full shuffled-control eligibility and model cost require measurement. [Approved Gate E](../models/05-1-Design-and-Development-Contract.md#gate-e-approved)

Under current M3 rules, reference/proposed share architecture and input opportunity, one scalar compatibility head and an event-contrast objective; proposed training adds the cross-relation term. Score is one minus compatibility, not attack probability. Changes to these rules need a recorded amendment. No new formula is selected in this report; exact current objectives remain in [M3](03-Study-Design.md#5-how-training-works).

Define each dimension, information path and intervention; check overlap and indirect leakage. Distinguish retrained ablations, prediction-time disruptions and the 16 anomaly-flag patterns. Controlled probes need preservation checks; incident labels do not identify those patterns. Maintain all 16 rows with unknown/coupled/unsupported cases visible.

Develop definitions, core pseudocode, derivations and conditional correctness arguments alongside decisions. 5.5 reviews continuously. A proof of causal retrieval, a numerical test and observed detection performance provide different evidence. Global optimality, novelty and probabilistic guarantees are unproved.

Gate C selects recent-plus-older retrieval without an age cutoff, bounded two-hop reach, cumulative/rolling summaries and explicit boundary handling. Initial quotas are 32 recent + 32 older per scope and fan-out four: at most 1,920 record occurrences before deduplication. These are starting settings, not measured feasibility or optimality. The [canonical decision](../models/05-1-Design-and-Development-Contract.md#gate-c-agreed) records exact scope, reasons and portability.

## Evidence, resources and handoff

The [5.1 tuning register](../models/05-1-Design-and-Development-Contract.md#tuning-register) separates C's agreed retrieval settings, the approved D/E starting model settings and F’s preflight limits. Later issues extend it with configuration constraints and the evidence or reruns each change requires.

**No M5 model results exist.** The fixed pilot has no matched positives: it supports mechanics/resources, not AP-based architecture selection. Complete full-development readiness, stochastic stability, fresh-process checkpoint repetition and actual resource records remain required. Partial populations cannot stand in for complete runs. Poor detection can be an honest finding.

On 9 November, the owner approved up to eight hours in Gate F for a local CPU versus Mac GPU preflight and a check for suitable replacement histories. Later budgets depend on those measurements. Cloud GPUs are an option if needed under the project’s data-use rules. [Gate F preflight](../models/05-1-Design-and-Development-Contract.md#gate-f-approved)

M5 acceptance requires the revised contract, implemented variants/controls, code-linked mathematical arguments, causal/loss/isolation/replay/failure checks, agreed complete readiness evidence, measured feasibility, human review and cumulative trial history. Plans alone establish none of these.

M6 retains fair tuning of **EdgeBank, adapted MIDAS-R, Isolation Forest and learned comparisons**, reviewed freezing and held-out evaluation. Reconcile any adopted protocol/interface changes before M6 integration. Independent 6.1A preparation can continue with model-dependent assumptions open. M7 consolidates final claims/extensions; **M8 owns reproduction on another machine**.

**Next action.** Prepare the matched local device profiles and donor-coverage audit. [Gate F preflight](../models/05-1-Design-and-Development-Contract.md#gate-f-approved)

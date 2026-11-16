# Milestone 5 — Model foundations, implementation and readiness

**Updated:** 16 November 2026. **Status:** 5.1 closed by the project owner. 5.2 accepted by the project owner. 5.3 accepted by the project owner. 5.4 accepted by the project owner. 5.5 is locally verified and accepted by the project owner. Gate F preflight is complete. Larger runs and M5 acceptance remain pending.

[Execution plan](../../Plan/Milestones/05-Model-Development.md) · [Open GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/5)

## Goal and reading route

M5 must deliver a justified, controllable temporal-graph anomaly model and a trustworthy implementation that M6 can evaluate fairly. We need explicit control over structural (S), temporal (T), contextual (C) and cross-relation (R) learning and their interactions. Whether separating these helps is a research question, not an established advantage.

**Start with [5.1's requirements and working workflow](../models/05-1-Design-and-Development-Contract.md).** Agree requirements → define controllability → assess retrieval/representations → choose architecture/objectives → specify mathematics/comparisons → budget preflight → implement and verify the paths to be measured → run preflight. The owner approved [Gate A](../models/05-1-Design-and-Development-Contract.md#gate-a-approved) on 8 November: controllable S/T/C/R investigation, the existing event-scoring task/foundation, and bounded M5 claims. The owner also approved [Gate B](../models/05-1-Design-and-Development-Contract.md#gate-b-approved): separate S/T/C processing within each relation, learned R interaction, targeted training, joint comparison and the 16-option priority table. Its eight core configurations are prioritized; six single-aspect configurations are secondary and two no-behavioral-input cases are excluded. The anomaly taxonomy remains separate. The owner agreed to the retrieval and representation policy in C and approved the starting architecture and objectives in D on 9 November. [Gate D decision](../models/05-1-Design-and-Development-Contract.md#gate-d-approved)

## Previous work and current change

M1 supplied a provisional cross-relation hypothesis and prior-work review. M2 established the CERT session/device mapping and data limits. M3 supplies the current study protocol. M4 completed prepared data, baseline adapters, evaluator, provenance and development verification; reuse this work.

On 8 November, the owner requested a fresh 5.1. The former attention architecture, 24h/32-record policy, training settings, runtime pins and numerical budget are no longer commitments. A temporary exact copy and recoverable Git revision are recorded in 5.1. They remain candidates, with no experiments to preserve or invalidate.

The owner permits reasoned reconsideration of M3/M4 decisions. Record the disputed rule, evidence, alternatives, adoption and effects before changing the operative protocol or reusing affected artifacts. No M3 amendment or M4 defect is established by this reset; M4's historical completion stands.

## Issues and dependencies

The local issue records track the seven work packages. GitHub issues summarize the current status and scope.

| Issue | Purpose now | State |
|---|---|---|
| [5.1 / #31](../models/05-1-Design-and-Development-Contract.md) | Requirements, decision gates, eventual formal design and budget | Gates A–F approved and issue closed by the owner. F budgets preflight only |
| [5.2 / #32](../models/05-2-Histories-and-Contrast-Sampling.md) | Histories, representations and training examples | Implemented, locally verified and accepted by the project owner |
| [5.3 / #33](../models/05-3-Reference-Training-and-Checkpoints.md) | Reference, training and checkpoint reconstruction | Implemented, locally verified and accepted by the project owner |
| [5.4 / #34](../models/05-4-Cross-Relation-Objective-and-Controls.md) | Objective and matched controls | Implemented, locally verified and accepted by the project owner |
| [5.5 / #35](../models/05-5-Correctness-and-Dependency-Probes.md) | Continuous formal review, S/T/C/R probes and correctness | Integrated synthetic checks verified locally and accepted by the project owner |
| [5.6 / #36](../models/05-6-Pilots-and-M6-Handoff.md) | Preflight and integrated readiness for M6 | Gate F preflight complete. Final readiness follows 5.7 |
| [5.7 / #41](../models/05-7-Runtime-Optimization.md) | Speed up the existing model and verify equivalent results | Locally verified on matched windows and a 10K-target mechanics run. Accepted by the project owner |

GitHub issue numbers refer to [the repository's issues](https://github.com/Hsenabbass/ADTG/issues); issue states were verified on 14 November 2026.

## Method and mathematical responsibilities

Graph preparation maps rows to nodes and timestamped event edges. The encoder learns from their connections and permitted attributes. C fixes bounded two-hop retrieval and recent-plus-older retention. D selects a TGAT-inspired encoder with two message-passing layers, width 64 and four attention heads. Each S/T/C encoder shares weights across session and device with a relation tag and processes separate histories. The reference and proposed model share cross-attention and a scalar scoring head. The proposed training adds the binary cross-relation objective to their common event objective. Separately identifiable S/T/C processing within each relation and targeted contrasts are approved starting decisions, with a joint comparator. Gate E specifies exact equations, causal contrast sampling, block updates and matched controls. Nine synthetic checks exercise edge cases. Full shuffled-control eligibility and model cost require measurement. [Approved Gate E](../models/05-1-Design-and-Development-Contract.md#gate-e-approved)

Under current M3 rules, reference/proposed share architecture and input opportunity, one scalar compatibility head and an event-contrast objective; proposed training adds the cross-relation term. Score is one minus compatibility, not attack probability. Changes to these rules need a recorded amendment. No new formula is selected in this report; exact current objectives remain in [M3](03-Study-Design.md#5-how-training-works).

Define each dimension, information path and intervention; check overlap and indirect leakage. Distinguish retrained ablations, prediction-time disruptions and the 16 anomaly-flag patterns. Controlled probes need preservation checks; incident labels do not identify those patterns. Maintain all 16 rows with unknown/coupled/unsupported cases visible.

Develop definitions, core pseudocode, derivations and conditional correctness arguments alongside decisions. 5.5 reviews continuously. A proof of causal retrieval, a numerical test and observed detection performance provide different evidence. Global optimality, novelty and probabilistic guarantees are unproved.

Gate C selects recent-plus-older retrieval without an age cutoff, bounded two-hop reach, cumulative/rolling summaries and explicit boundary handling. Initial quotas are 32 recent + 32 older per scope and fan-out four: at most 1,920 record occurrences before deduplication. These are starting settings, not measured feasibility or optimality. The [canonical decision](../models/05-1-Design-and-Development-Contract.md#gate-c-agreed) records exact scope, reasons and portability.

## Evidence, resources and handoff

The [5.1 tuning register](../models/05-1-Design-and-Development-Contract.md#tuning-register) separates C's agreed retrieval settings, the approved D/E starting model settings and F’s preflight limits. Later issues extend it with configuration constraints and the evidence or reruns each change requires.

**5.2 verification.** A scan oracle and fixtures checked causal replay, feature reconstruction and sampler behavior. A manifest-backed pilot smoke check reached the first training group. [Implementation and checks](../models/05-2-Histories-and-Contrast-Sampling.md#verification-and-handoff)

**5.3 verification.** The event-only reference trains with both histories and supports independent frozen checkpoint validation. CPU and Apple MPS fixture checks covered forward and backward execution. A fresh process restored the checkpoint and reproduced synthetic validation scores. [Implementation and checks](../models/05-3-Reference-Training-and-Checkpoints.md#running-and-evidence)

**5.4 verification.** All four fits ran on synthetic fixtures with matching event plans and optimizer boundaries. The auxiliary gradient matched a direct calculation, and the selected proposed checkpoint produced a separate, repeatable inference diagnostic. [Implementation and checks](../models/05-4-Cross-Relation-Objective-and-Controls.md#evidence-and-handoff)

**5.5 verification.** The integrated checks passed strict replay and verified the loss and control paths. The taxonomy probes produced synthetic witnesses for all 16 flag patterns, and the controlled scorer learned the pairing with matched marginals. The donor probe exposed residual differences within a matched bin. [Integrated checks and probes](../models/05-5-Correctness-and-Dependency-Probes.md#dependency-and-shortcut-results)

**CERT detection results remain pending.** The fixed pilot has no matched positives: it supports mechanics/resources, not AP-based architecture selection. Complete full-development readiness, stochastic stability, fresh-process checkpoint repetition and actual resource records remain required. Partial populations cannot stand in for complete runs. Poor detection can be an honest finding.

**Gate F preflight.** CPU training was faster in all six matched comparisons. History retrieval and contrast sampling took 57–84% of CPU training time. In a chronological 4,096-target pilot audit, 2,220 targets had a required shuffle path fail. The strict shuffled pilot is unavailable at the tested settings and seed. Review the cost and control before allocating larger runs. [Timings, donor coverage and estimates](../models/05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results)

**5.7 optimization.** The proposed model trained 2.26–3.77 times faster on the Mac CPU in the three matched windows, with unchanged sampler and optimizer-boundary digests. History and training-example preparation still dominate the cost. A 10K-target run completed training and frozen scoring in about 27 minutes on the Mac CPU. The follow-up cut the 10K training phase from 21 min 10 s to 17 min 23 s cold and measured 17 min 38 s warm. The matched two-epoch check produced byte-identical weights. [5.7 results](../models/05-7-Runtime-Optimization.md#matched-window-results)

M5 acceptance requires the revised contract, implemented variants/controls, code-linked mathematical arguments, causal/loss/isolation/replay/failure checks, agreed complete readiness evidence, measured feasibility, human review and cumulative trial history. Plans alone establish none of these.

M6 retains fair tuning of **EdgeBank, adapted MIDAS-R, Isolation Forest and learned comparisons**, reviewed freezing and held-out evaluation. Reconcile any adopted protocol/interface changes before M6 integration. Independent 6.1A preparation can continue with model-dependent assumptions open. M7 consolidates final claims/extensions; **M8 owns reproduction on another machine**.

**Proposed handoff.** Use the accepted 5.7 timing evidence to set the readiness budget. Then use a small fixed-settings run and a fresh-process checkpoint check to show the integrated model is ready at a measured cost. Resolve the strict shuffle and joint-encoder scope in 5.6. Move model changes and training choices to M6 validation. The current M5 exit criteria apply until the revised scope is adopted. [5.7 plan](../models/05-7-Runtime-Optimization.md) · [Proposed 5.6 readiness scope](../models/05-6-Pilots-and-M6-Handoff.md#proposed-readiness-scope-after-57)

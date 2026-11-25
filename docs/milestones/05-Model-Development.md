# Milestone 5 — Model development

**Updated:** 26 November 2026. **Status:** Version 2 is complete. The project owner accepted the handoff and M5 scope on 26 November 2026 after documentation review. GitHub milestone 5 and issue #36 are closed. Independent review of M6 comparison readiness remains pending.

[Execution plan](../../Plan/Milestones/05-Model-Development.md) · [GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/5)

## What M5 delivers

Version 2 is a small model that trains on a local CPU and gives every recorded session or device event one anomaly score. M3 supplies the study protocol and M4 supplies the prepared observations and evaluation interface. M5 built and checked the proposed model so M6 can test whether explicitly teaching it how the two histories fit together improves detection. Start with the event example, then read the checks and the M6 handoff. [M3 protocol](03-Study-Design.md) · [M4 pipeline](04-Pipeline-and-Baselines.md)

The first model took roughly 24 hours for six short Mac development runs. In one profile, preparing histories and altered examples accounted for about two-thirds of training time. With about $100 available, Version 2 uses directly connected earlier events and a small network that averages their learned descriptions. [Version 1 Mac results](06-Controlled-Evaluation.md#mac-training-results) · [Version 1 runtime profile](../models/05-7-Runtime-Optimization.md#10k-mechanics-result)

## Follow one event

Suppose Maya connects a device to PC-12 at 09:07. The model builds separate summaries of earlier session and device activity. Each summary covers the same user–computer pair, the user on other computers, and other users on that computer. The model keeps the latest eight events per group by default and can also use how recently and how often activity occurred. Events at 09:07 see only history from before 09:07. The replay adds those events to the graph after the group has been processed. [Inputs and replay](../models/05-2-Histories-and-Contrast-Sampling.md)

During training, the ordinary exercise changes one of the computer, time or action fields. The cross-relation exercise, called R, keeps Maya's device event and device history fixed and replaces the session history with one from a comparable earlier pair. Both exercises reward higher compatibility for the recorded input and lower compatibility for the altered input. If the R search fails, a usable ordinary example can still contribute. The average ordinary penalty and the average R penalty use their own eligible event counts. The training objective adds the ordinary average to **0.5 times** the R average under the starting settings. [Training objective and eligibility](../models/05-4-Cross-Relation-Objective-and-Controls.md)

At scoring time, the model uses the actual device event and both genuine histories. The anomaly score is **1 minus compatibility**. For example, compatibility of 0.85 gives an anomaly score of 0.15. The score ranks events by how poorly they fit the learned patterns. A saved checkpoint can rebuild the permitted history and score the same events with frozen weights. [Model and checkpoints](../models/05-3-Reference-Training-and-Checkpoints.md)

## Checks and evidence

| Issue | What it established | Owner acceptance |
|---|---|---|
| [5.1 — Design](../models/05-1-Design-and-Development-Contract.md) | Defined the model, causal inputs, both exercises, and pilot limits. | 25 November |
| [5.2 — Histories and sampling](../models/05-2-Histories-and-Contrast-Sampling.md) | Checked retrieval against a direct scan and verified the sampler on small fixtures and prepared CERT input. | 25 November |
| [5.3 — Training and scoring](../models/05-3-Reference-Training-and-Checkpoints.md) | Checked the loss, weight updates and recovery of fixture scores from a saved checkpoint in a fresh process. | 25 November |
| [5.4 — Swap objective](../models/05-4-Cross-Relation-Objective-and-Controls.md) | Verified the isolated history swap in both directions, and recorded search failures and donor differences. | 25 November |
| [5.5 — Correctness and learning probe](../models/05-5-Correctness-and-Dependency-Probes.md) | In a balanced synthetic example, either history alone carried equal evidence for matches and mismatches. End-to-end training missed the pairing across four seeds. With the relevant cue supplied, the scoring head learned the pairing. | 25 November |
| [5.6 — Pilot and handoff](../models/05-6-Pilots-and-M6-Handoff.md) | Matched CPU and Apple GPU runs checked local cost, swap counts and reproducible frozen scores on CERT. The full suite had 225 passes with native GPU access. | 26 November |

On the matched 10,000-event mechanics pilot, training took **2.89 seconds on CPU** and **11.17 seconds on Apple GPU**. Peak process memory was **3.07 GiB** and **4.32 GiB**, respectively. Both runs found 4,241 usable swaps. The rate was **61.3% for session events** and **8.8% for device events**, so in that window device events received much less of the extra training signal. Donors can differ in recency even when their counts match. [Measured pilots and donor review](../models/05-6-Pilots-and-M6-Handoff.md#version-2-pilot-results)

The owner also requested exploratory fits on 10K, 50K and 100K training windows. On the shared, label-enriched 1,000-event validation sample, the best observed average precision was **0.340 at 10K**, **0.580 at 50K** and **0.525 at 100K**. These four fits and 15 checkpoint evaluations used one seed and nested windows. They inform the next experiments, with broader validation and held-out quality still open. [Diagnostic results](../evaluation/06-1-Comparison-Readiness.md#version-2-fixed-10k-validation-diagnostic) · [Run archive](../../verification/m6_mac_v2_diagnostics.json)

## Handoff to M6

- Use the accepted CPU implementation, causal replay, separate histories and checkpoint interface. Budget complete validation using the measured local costs. The owner moved further runtime work out of M5. [Handoff package](../models/05-6-Pilots-and-M6-Handoff.md#version-2-handoff) · [Runtime review](../models/05-7-Runtime-Optimization.md#version-2-runtime-assessment)
- Test whether R helps by comparing the same model with the swap exercise enabled and disabled, with both genuine histories available in both cases. Match comparison conditions, check control eligibility, and count earlier development exposures under M3. [Comparison readiness](../evaluation/06-1-Comparison-Readiness.md#61b--integrated-readiness-after-m5)
- Set training size, passes and validation selection in M6. Confirm the comparison setup before tuning, and freeze it before held-out evaluation. Treat swap coverage, the synthetic pairing failure and the limited validation sample as limits on what we can claim. [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md)

<details>
<summary>Version 1 — accepted historical milestone report</summary>

The report below applies to the first version. Its approvals and run results do not establish Version 2 readiness.

**Updated:** 16 November 2026. **Status:** 5.1 closed by the project owner. 5.2 accepted by the project owner. 5.3 accepted by the project owner. 5.4 accepted by the project owner. 5.5 is locally verified and accepted by the project owner. 5.7 is accepted. 5.6 completed Gate F and bounded readiness. The project owner accepted 5.6 and the bounded scope on 16 November 2026. M5 is complete.

[Execution plan](../../Plan/Milestones/05-Model-Development.md) · [GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/5)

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
| [5.6 / #36](../models/05-6-Pilots-and-M6-Handoff.md) | Preflight and integrated readiness for M6 | Gate F and bounded readiness verified and accepted |
| [5.7 / #41](../models/05-7-Runtime-Optimization.md) | Speed up the existing model and verify equivalent results | Locally verified on matched windows and a 10K-target mechanics run. Accepted by the project owner |

GitHub issue numbers refer to [the repository's issues](https://github.com/Hsenabbass/ADTG/issues); the project owner authorized closing #36, #41 and M5 on 16 November 2026.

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

**CERT detection results remain pending.** The fixed pilot has no matched positives. The bounded M5 run used training observations for mechanics only. Real quality comparisons and seed stability belong in M6 under the accepted evaluation scope.

**Gate F preflight.** CPU training was faster in all six matched comparisons. History retrieval and contrast sampling took 57–84% of CPU training time. In a chronological 4,096-target pilot audit, 2,220 targets had a required shuffle path fail. The strict shuffled pilot is unavailable at the tested settings and seed. Review the cost and control before allocating larger runs. [Timings, donor coverage and estimates](../models/05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results)

**5.7 optimization.** The proposed model trained 2.26–3.77 times faster on the Mac CPU in the three matched windows, with unchanged sampler and optimizer-boundary digests. History and training-example preparation still dominate the cost. A 10K-target run completed training and frozen scoring in about 27 minutes on the Mac CPU. The follow-up cut the 10K training phase from 21 min 10 s to 17 min 23 s cold and measured 17 min 38 s warm. The matched two-epoch check produced byte-identical weights. [5.7 results](../models/05-7-Runtime-Optimization.md#matched-window-results)

**5.6 bounded readiness.** On Mac CPU, both models fit the same 256 targets, matched on initialization, contrasts and update boundaries. A fresh process reproduced all 256 later scores per model exactly. Strict shuffle lacked a required donor path on 190 of 256 fit targets. This limits which comparisons can run as designed. [Results and handoff](../models/05-6-Pilots-and-M6-Handoff.md#bounded-readiness-after-57)

M6 retains fair tuning of **EdgeBank, adapted MIDAS-R, Isolation Forest and learned comparisons**, reviewed freezing and held-out evaluation. Reconcile any adopted protocol/interface changes before M6 integration. Independent 6.1A preparation can continue with model-dependent assumptions open. M7 consolidates final claims/extensions; **M8 owns reproduction on another machine**.

**Closure decision.** The project owner accepted the bounded check in place of the earlier pilot/full-development readiness matrix, with the recorded limits for strict shuffle and the two joint encoders. M3 still governs M6. Resolve any change to required comparisons or evaluation populations prospectively before selection. [Comparison limits](../models/05-6-Pilots-and-M6-Handoff.md#control-dispositions-for-approval)

</details>

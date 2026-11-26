# Milestone 5 — Model development

**Updated:** 26 November 2026. **Status:** Complete. The project owner accepted 5.1–5.5 on 25 November and the 5.6 handoff on 26 November 2026. The milestone and all six active issues are closed. Independent review of comparison readiness belongs to M6. [Execution plan](../../Plan/Milestones/05-Model-Development.md) · [GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/5)

## What M5 delivers

M5 developed a temporal-graph model that trains locally and assigns one anomaly score to each observed CERT session or device event. It reads directly connected earlier events and summarizes them with a small neural network. M3 supplies the study protocol and M4 supplies the prepared data, baselines and evaluation interface. The proposed model makes it possible to test whether explicitly training on how the two histories fit together improves detection. [M3 protocol](03-Study-Design.md) · [M4 pipeline](04-Pipeline-and-Baselines.md)

| Issue | What it delivered |
|---|---|
| [5.1 · Design](../models/05-1-Design-and-Development-Contract.md) | Defined inputs, architecture, training objectives, initial settings and pilot limits. |
| [5.2 · Histories and sampling](../models/05-2-Histories-and-Contrast-Sampling.md) | Implemented strictly earlier retrieval and checked the indexed result against a direct scan. |
| [5.3 · Training and checkpoints](../models/05-3-Reference-Training-and-Checkpoints.md) | Implemented fitting and verified frozen scoring after a checkpoint reload. |
| [5.4 · Cross-relation objective](../models/05-4-Cross-Relation-Objective-and-Controls.md) | Verified that a swap changes only the intended history block and audited eligible examples. |
| [5.5 · Correctness and learning](../models/05-5-Correctness-and-Dependency-Probes.md) | Tested implementation invariants, the taxonomy and whether the model learns a controlled pairing. |
| [5.6 · Pilot and handoff](../models/05-6-Pilots-and-M6-Handoff.md) | Measured cost, swap coverage and checkpoint score agreement on Mac CPU and Apple GPU. |

## Follow one event

Suppose Maya connects a device to PC-12 at 09:07. The model builds separate session and device histories using events strictly before 09:07. For each relation, it groups earlier events by the exact user–computer pair, the same user on other computers, and other users on the same computer. A shared neural network encodes the latest eight events per group by default and averages their vectors. Occupancy, counts and elapsed times give additional context. A small scoring network combines the current event and both history summaries. The entire timestamp group reads the same earlier prefix before its genuine events enter the graph. [Model and information boundary](../models/05-1-Design-and-Development-Contract.md#inputs-and-information-boundary)

Training uses two exercises. The **event exercise** tries one type of change per target: replace the computer (**S**), move the event to an eligible earlier time (**T**), or change the action (**C**). The **cross-relation exercise (R)** keeps Maya's device event and its device history fixed. It replaces the session history with one from another earlier pair, matched on group occupancy and approximate volume. Both exercises reward higher compatibility for the genuine input and lower compatibility for the altered input. Incident labels stay outside training. [Sampling and eligibility](../models/05-2-Histories-and-Contrast-Sampling.md) · [Swap definition and audit](../models/05-4-Cross-Relation-Objective-and-Controls.md)

Let $`L_{\mathrm{event}}`$ be the average paired loss over valid event alterations, and $`L_{\mathrm{cross}}`$ the average over accepted swaps. Each uses its own denominator. For example, two valid alterations and one accepted swap give denominators two and one. An empty swap set contributes zero. The starting objective is

```math
L=L_{\mathrm{event}}+0.5\,L_{\mathrm{cross}}.
```

At inference, both histories are genuine and the weights are frozen. If $g_e$ is the compatibility logit for event $e$ and $`\sigma`$ is the sigmoid, the score is

```math
s(e)=1-\sigma(g_e)=\sigma(-g_e).
```

A compatibility of 0.85 gives an anomaly score of 0.15. Higher scores rank events as less compatible with the learned patterns. The [formal contract](../models/05-1-Design-and-Development-Contract.md#formal-contract-and-verification) defines the paired loss and its eligibility rules.

## Checks and evidence

**Controlled pairing.** The fixture used two genuine pairs and their two crossed counterparts. Each individual history appeared once in each class, so any scorer using only one history gave the same multiset of scores to both classes. End-to-end training ranked at least one genuine target below its own swap in all four tested seeds. With the relevant event-order cue supplied, the scoring head separated all four cases. This establishes that the head can represent the pairing when the cue is available. Learning that cue from the histories remains open. [Argument and test results](../models/05-5-Correctness-and-Dependency-Probes.md#learning-results)

**Local feasibility.** A matched 10,000-event pilot used the same complete training groups, initialization and sampler on both devices. Fit and replay used warmup and training observations. The regression suite passed all 225 tests with native Apple GPU access.

| Device | One training pass | Fit with setup and saves | Peak process RAM |
|---|---:|---:|---:|
| Mac CPU | 2.89 s | 18.74 s | 3.07 GiB |
| Apple GPU | 11.17 s | 25.56 s | 4.32 GiB |

Fresh-process checkpoint replay scored the same event IDs. The maximum score difference between the independently fitted CPU and GPU models was about 0.00000012, within the declared absolute tolerance of 0.00001. Both devices accepted swaps for **4,241 of 10,000 targets**, including **3,922 of 6,394 session targets (61.3%)** and **319 of 3,606 device targets (8.8%)**. The R exercise reached the two relations at different rates. Matched donors can also differ in recency. [Pilot results and reproduction steps](../models/05-6-Pilots-and-M6-Handoff.md#pilot-results)

**Exploratory validation.** The model was also fit on three nested chronological training windows. The table reports the highest average precision (AP) among passes 5, 10, 15 and 20, with both recall values taken at that same checkpoint. AP summarizes the precision–recall curve. Recall at $k$ is the number of labeled positives among the $k$ highest-scored events divided by the total number of labeled positives in the sample.

| Training events | Pass at highest AP | AP | Recall@50 | Recall@100 |
|---:|---:|---:|---:|---:|
| 10,000 | 15 | 0.3400 | 32.8% | 36.2% |
| 50,001 | 10 | 0.5798 | 58.6% | 65.5% |
| 100,000 | 10 | 0.5246 | 44.8% | 58.6% |

The 50,001-event window ends on a complete timestamp group. All runs reused seed 42 and the same label-enriched 1,000-event validation sample with 58 labeled positives. Larger windows also changed the number of optimizer updates per pass. These are development results for the tested schedules and sample. The three longer fits and the separate five-pass 10K fit count as four fits and 15 checkpoint evaluations. Full-validation selection and held-out evaluation remain in M6. [Diagnostic results](../evaluation/06-1-Comparison-Readiness.md#one-hop-exploratory-validation) · [Run archive](../../verification/one_hop_mac_diagnostics.json)

## Handoff to M6

Use the accepted CPU model and checkpoint replay. In 6.1, review the comparison population, control eligibility, validation cost and prior trial exposure before tuning. The main comparison holds the architecture and both genuine input histories fixed and varies whether **R contributes to training**. The resulting difference estimates the value of the R exercise under matched conditions. Swap coverage, donor recency and the controlled pairing result limit what can be attributed to learning cross-relation alignment. Further runtime work belongs to M6 if validation cost requires it, or to M7 for a larger extension. [Accepted handoff](../models/05-6-Pilots-and-M6-Handoff.md#handoff-to-m6) · [Comparison readiness](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks)

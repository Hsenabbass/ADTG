# 05 — Model foundations, implementation and readiness

**Team reading:** [Main M5 report](../../docs/milestones/05-Model-Development.md) · [5.1 Version 2 design](../../docs/models/05-1-Design-and-Development-Contract.md)

**Updated:** 26 November 2026. **Status:** Version 2 complete. The owner accepted 5.1–5.5 on 25 November and the 5.6 handoff on 26 November after documentation review. Further runtime optimization was deferred. Version 1's bounded acceptance remains in the main report.

**GitHub:** [Milestone 5](https://github.com/Hsenabbass/ADTG/milestone/5), issues [#31](https://github.com/Hsenabbass/ADTG/issues/31)–[#36](https://github.com/Hsenabbass/ADTG/issues/36). [#41](https://github.com/Hsenabbass/ADTG/issues/41) retains the earlier runtime work and Version 2 review.

## Scope and order

M5 delivered one proposed model that trains and scores on local CPU. It reads directly connected earlier session and device events. It learns from one event alteration when available, with a separate exercise for how the two histories fit together. It uses the M4 prepared data and replay interface. The [M3 protocol](../../docs/milestones/03-Study-Design.md) governs the comparison and evaluation.

The matched CPU and Apple GPU runs in 5.6 measured pilot costs and swap coverage. The [runtime review](../../docs/models/05-7-Runtime-Optimization.md#version-2-runtime-assessment) supports handing off the current CPU implementation. [6.1B](../../docs/evaluation/06-1-Comparison-Readiness.md#61b--integrated-readiness-after-m5) owns comparison readiness and runtime follow-up if the workload calls for it.

| Issue | Version 2 work | Current status |
|---|---|---|
| [5.1 — Design](../../docs/models/05-1-Design-and-Development-Contract.md) | Requirements, fields and switches, model, training, mathematical checks and pilot limits. | Approved and closed on 25 November. |
| [5.2 — Histories and training examples](../../docs/models/05-2-Histories-and-Contrast-Sampling.md) | Implement exact one-hop queries, one S/T/C draw and bounded other-history replacement. Verify against direct examples. | Approved and closed on 25 November. |
| [5.3 — Training and checkpoints](../../docs/models/05-3-Reference-Training-and-Checkpoints.md) | Fit, save, restore and score with the proposed model. | Approved and closed on 25 November. |
| [5.4 — Cross-relation objective](../../docs/models/05-4-Cross-Relation-Objective-and-Controls.md) | Verify replacement isolation, loss and eligibility for the proposed model. | Approved and closed on 25 November. |
| [5.5 — Correctness and probes](../../docs/models/05-5-Correctness-and-Dependency-Probes.md) | Maintain the formal checks, field audit and controlled S/T/C/R examples. | Approved and closed on 25 November. |
| [5.6 — Pilots and M6 handoff](../../docs/models/05-6-Pilots-and-M6-Handoff.md) | Measure local mechanics, resource cost, eligible examples and checkpoint parity. | CPU and Apple GPU verified locally. Owner accepted on 26 November. |

## Evidence and exit

Follow the [5.1 pilot limits](../../docs/models/05-1-Design-and-Development-Contract.md#f--local-preflight-and-handoff). The first run uses training observations for mechanics and timing. Cost and coverage determine whether a larger run is feasible. Keep raw data, checkpoints and predictions local. Record every fit and validation exposure, including prior-version attempts. The old 10K/25K/50K model pairs and their metrics stay in the historical [M6 record](../../docs/milestones/06-Controlled-Evaluation.md#mac-training-results).

- [x] The owner accepted the Version 2 design in 5.1 on 25 November 2026.
- [x] 5.2–5.5 verify strict chronology, examples, model inputs, loss and checkpoint replay, and record the controlled-case results. The owner has accepted through 5.5.
- [x] 5.6 records local pilot results, resource and coverage limits, and owner acceptance of the Version 2 handoff.
- [x] The handoff identifies remaining comparisons and limits. M6 owns validation selection, freeze and held-out evaluation.

The next step is 6.1B review of the handoff, including comparison feasibility and measured validation costs. A third CERT relation remains a later extension. Try it first as history for the same scoring population before expanding the targets or moving to another dataset.

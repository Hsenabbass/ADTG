# Working documents

Start with one main team report per milestone. Each explains the goal, issue summaries, methods, important formulas, findings, limits and handoff in simple language. Open its linked issue files for technical detail.

| Milestone | Main team reference |
|---|---|
| M1 — Research foundations | [Research foundations and hypothesis](milestones/01-Research-Foundations.md) |
| M2 — Data feasibility | [CERT data feasibility and selection](milestones/02-Data-Feasibility.md) |
| M3 — Study design | [Main study protocol](milestones/03-Study-Design.md) — authoritative study protocol |
| M4 — Pipeline and baselines | [Pipeline and baselines](milestones/04-Pipeline-and-Baselines.md) |
| M5 — Model development | [Model and pilots](milestones/05-Model-Development.md) — complete under the accepted bounded scope. [5.2 history and sampling](models/05-2-Histories-and-Contrast-Sampling.md) is accepted. [5.3 reference and checkpoints](models/05-3-Reference-Training-and-Checkpoints.md) is accepted. [5.4 cross-relation objective and controls](models/05-4-Cross-Relation-Objective-and-Controls.md) is accepted. [5.5 integrated checks and probes](models/05-5-Correctness-and-Dependency-Probes.md) is accepted. [5.6 readiness](models/05-6-Pilots-and-M6-Handoff.md) completed Gate F and verified bounded readiness, accepted by the project owner. [5.7 runtime optimization](models/05-7-Runtime-Optimization.md) is accepted |
| M6 — Controlled evaluation | [Comparisons and evaluation](milestones/06-Controlled-Evaluation.md) — six Mac diagnostic fits recorded, with a [resource-focused scope](../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope) |

The [documentation standard](DOCUMENTATION.md) defines this format and the [mathematical specification/evidence requirements](DOCUMENTATION.md#mathematical-specification-and-evidence). Mathematical rigor is a [project-wide principle](../Plan/README.md#mathematical-foundation-and-credibility), developed alongside the method rather than postponed to final verification or writing. `Plan/` tracks work and acceptance; `docs/` holds findings. M1/M2 issues are closed but final milestone review remains pending, including the FusionITD addition. M3 decisions are agreed. M4 is complete under the revised scope: development runs verified and teammate reviews approved; cross-machine reproduction is assigned to M8. M6 tunes all three classical baselines fairly before final comparisons.

Detailed files live in [research](research/README.md), `data/`, [protocol](protocol/README.md) and `baselines/`, with M5 records in `models/` and M6 records in `evaluation/`. The [M5 plan](../Plan/Milestones/05-Model-Development.md) defines entry to integrated M6 work; the [M6 plan](../Plan/Milestones/06-Controlled-Evaluation.md) also identifies preparation that can begin independently. Keep each issue's evidence in one report. Source PDFs and machine-readable verification records support those reports. Raw/prepared data, predictions and checkpoints remain local under M2's recorded use scope.

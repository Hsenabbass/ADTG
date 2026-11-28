# Working documents

**M6.2 model handoff.** [Results, model specifications and reproduction commands](evaluation/06-2-Validation-Tuning-and-Selection.md#tsc-model-handoff)

Start with one main team report per milestone. Each explains the goal, issue summaries, methods, important formulas, findings, limits and handoff in simple language. Open its linked issue files for technical detail.

| Milestone | Main team reference |
|---|---|
| M1 — Research foundations | [Research foundations and hypothesis](milestones/01-Research-Foundations.md) |
| M2 — Data feasibility | [CERT data feasibility and selection](milestones/02-Data-Feasibility.md) |
| M3 — Study design | [Main study protocol](milestones/03-Study-Design.md) — authoritative study protocol |
| M4 — Pipeline and baselines | [Pipeline and baselines](milestones/04-Pipeline-and-Baselines.md) |
| M5 — Model development | [Model and pilots](milestones/05-Model-Development.md) — complete. The owner accepted the [M5 model handoff](models/05-6-Pilots-and-M6-Handoff.md#handoff-to-m6) on 26 November 2026. |
| M6 — Controlled evaluation | [Comparisons and evaluation](milestones/06-Controlled-Evaluation.md) — shared experiment pipeline verified locally and handed off with owner approval. 6.2 has a verified July R-on reference and an approved three-period comparison with EdgeBank ready to run. |

The [documentation standard](DOCUMENTATION.md) defines this format and the [mathematical specification/evidence requirements](DOCUMENTATION.md#mathematical-specification-and-evidence). Mathematical rigor is a [project-wide principle](../Plan/README.md#mathematical-foundation-and-credibility), developed alongside the method rather than postponed to final verification or writing. `Plan/` tracks work and acceptance; `docs/` holds findings. M1/M2 issues are closed but final milestone review remains pending, including the FusionITD addition. M3 decisions are agreed. M4 is complete under the revised scope: development runs verified and teammate reviews approved; cross-machine reproduction is assigned to M8. M6 tunes all three classical baselines fairly before final comparisons.

Detailed files live in [research](research/README.md), `data/`, [protocol](protocol/README.md) and `baselines/`, with M5 records in `models/` and M6 records in `evaluation/` (including [6.1 shared experiment pipeline](evaluation/06-1-Comparison-Readiness.md)). The [M6 plan](../Plan/Milestones/06-Controlled-Evaluation.md) links the runner, selection, freeze and held-out issue records. Keep each issue's evidence in one report. Source PDFs and machine-readable verification records support those reports. Raw/prepared data, predictions and checkpoints remain local under M2's recorded use scope.

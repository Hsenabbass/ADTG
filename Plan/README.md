# ADTG research plan

Updated December 4, 2026. The next M1 task is to reproduce a crossed-history pilot and audit which cross-relation observations GraphMixer and DyGFormer can use. Then test a matched Temporal Graph Network (TGN) with shared and relation-specific memory, with R on and off in each. This comparison tests whether separate memory helps the detector benefit from R. Native competitor reproduction and project-owner review are pending. [M1 plan](Milestones/01-Competitor-Reproduction.md) · [Crossed-history handoff](../docs/01-1-Crossed-History.md)

The five-model development comparisons on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR are the course-project backup. R adds an auxiliary objective that teaches a model to recognize mismatched history from another relation. R-off uses the same ordinary training objective and typed evidence. Freeze the final common benchmark after the memory and component decisions, with 50 alerts per source day and case recall as the CERT headline. [Course backup](../docs/milestones/01-Competitor-Reproduction.md#course-project-backup) · [Final benchmark plan](../docs/benchmarking/04-2-Model-Benchmark.md)

| Milestone | Plan | Team report | Status |
| --- | --- | --- | --- |
| M1 — Competitor reproduction and R hypothesis | [Plan](Milestones/01-Competitor-Reproduction.md) | [Report](../docs/milestones/01-Competitor-Reproduction.md) | Active |
| M2 — Component exploration | [Plan](Milestones/02-Component-Exploration.md) | [Report](../docs/milestones/02-Component-Exploration.md) | [M3 shortlist selected](../docs/milestones/02-Component-Exploration.md#m3-shortlist) for preprocessing, TGN training and CERT validation. |
| M3 — Model development and refinement | [Plan](Milestones/03-Model-Development.md) | [Report](../docs/milestones/03-Model-Development.md) | Development underway, freeze pending |
| M4 — Benchmarking and paper | [Plan](Milestones/04-Benchmarking-and-Paper.md) | [Report](../docs/milestones/04-Benchmarking-and-Paper.md) | Planned |

## Working agreements

- Use the [M2.1 preprocessing design](../docs/exploration/02-1-Preprocessing.md#evidence-at-arrival) for all future tests unless the experiment explicitly specifies an alternative.
- Use the [standalone 32-neighbor validator](../docs/exploration/02-3-Validator.md#m3-handoff) as the CERT default and as the baseline on new datasets.
- Use earlier observations for arrival scoring. Keep annotations in evaluation and record any prior exposure when selecting held-forward data.
- Document candidate decisions and their evidence in the linked report or issue. Keep implementation checks, independent reproduction, and project acceptance distinct. The project owner assigns contributors and reviewers.
- Keep run artifacts and per-event evidence in local storage. Record versions, settings, data boundaries, and reproduction steps with each result.

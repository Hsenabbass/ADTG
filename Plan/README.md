# ADTG research plan

Updated December 4, 2026. M1 is active. The five-model development comparisons are complete on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. The current recommendation is to use crossed-history R for the GraphMixer, DyGFormer, and TGN comparison and test what relation-specific TGN memory adds. Native reproduction and review are pending. [M1 benchmark goal](../docs/milestones/01-Competitor-Reproduction.md#benchmark-goal-and-evidence-required) · [Crossed-history handoff](../docs/01-1-Crossed-History.md)

The research question is whether explicitly learning dependencies between relation types improves anomaly ranking for observed events. R-on uses an auxiliary objective that teaches the model to recognize mismatched history from another relation. R-off uses the same ordinary training objective and typed evidence. The current CERT r5.2 development comparison covers file, logon, and device events with a shared default of 50 alerts per source day. [Prospectus](../Research%20Prospectus/paper.pdf) · [Current study](../docs/Three-Relation-Study.md)

| Milestone | Plan | Team report | Status |
| --- | --- | --- | --- |
| M1 — Competitor reproduction and R hypothesis | [Plan](Milestones/01-Competitor-Reproduction.md) | [Report](../docs/milestones/01-Competitor-Reproduction.md) | Active |
| M2 — Component exploration | [Plan](Milestones/02-Component-Exploration.md) | [Report](../docs/milestones/02-Component-Exploration.md) | [M3 shortlist selected](../docs/milestones/02-Component-Exploration.md#m3-shortlist) for preprocessing, TGN training and CERT validation. |
| M3 — Model development and refinement | [Plan](Milestones/03-Model-Development.md) | [Report](../docs/milestones/03-Model-Development.md) | Planned |
| M4 — Benchmarking and paper | [Plan](Milestones/04-Benchmarking-and-Paper.md) | [Report](../docs/milestones/04-Benchmarking-and-Paper.md) | Planned |

## Working agreements

- Use the [M2.1 preprocessing design](../docs/exploration/02-1-Preprocessing.md#evidence-at-arrival) for all future tests unless the experiment explicitly specifies an alternative.
- Use the [standalone 32-neighbor validator](../docs/exploration/02-3-Validator.md#m3-handoff) as the CERT default and as the baseline on new datasets.
- Use earlier observations for arrival scoring. Keep annotations in evaluation and record any prior exposure when selecting held-forward data.
- Document candidate decisions and their evidence in the linked report or issue. Keep implementation checks, independent reproduction, and project acceptance distinct. The project owner assigns contributors and reviewers.
- Keep run artifacts and per-event evidence in local storage. Record versions, settings, data boundaries, and reproduction steps with each result.

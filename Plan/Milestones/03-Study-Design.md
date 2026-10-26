# 03 — Task and study design

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Findings from 01 + the team-reviewed [dataset selection](../../docs/data/02-Data-Feasibility.md) in 02 | **Next review:** Set when assigned

**Goal:** define a fair, measurable experiment before substantial implementation.

## Work

- [ ] Define scored events, graph types/attributes, and normality assumptions. Decide whether one or both relation types receive scores.
- [ ] Specify event ordering, equal timestamps, data availability, initial history policy, and state updates. Distinguish historical memory from parameter training.
- [ ] Choose initial training/supervision and anomaly-generation approaches from the literature. State what each label or generated example can establish.
- [ ] Define chronological splits, held-out test material, preprocessing rules, development-label use, and model-selection boundaries.
- [ ] Select primary/supporting metrics, credible comparisons, comparable input/tuning budgets, uncertainty approach, and one course-relevant real-world constraint. Agree with the instructor where required.
- [ ] Agree a shared event format and scoring/evaluation interface for implementation. Record unresolved options as development experiments.

**Done when:** the team can explain how the study isolates cross-relation learning and avoids future-information leakage. Reserve test material before model-guided exploration. Resolve details before their dependent experiments, not every possible design question now.

**Handoff:** one versioned protocol and interface specification for 04–06. Daily top-K, score calibration, and live deployment are not assumed.

## Working record

- Next action: combine 01/02 findings into an initial protocol.
- Output/evidence links: [r5.2 findings and selection](../../docs/data/02-Data-Feasibility.md)
- Decisions / open issues: scored population, history, supervision, comparisons, and metrics.

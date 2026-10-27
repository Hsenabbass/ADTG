### 03 — Task and study design
**Status:** In progress — Issue 3.2 complete; 3.1 and 3.3 active | **Owner:** Project team (Zahweh on 3.2) | **Reviewer:** Project team
**Needs:** Findings from 01 + the team-reviewed [dataset selection](../../docs/data/02-Data-Feasibility.md) in 02 | **Updated:** 27 October 2026
**Goal:** define a fair, measurable experiment before substantial implementation.

#### Work
*  [ ] Define scored events, graph types/attributes, and normality assumptions. Decide whether one or both relation types receive scores. *(Issue 3.1)*
*  [ ] Specify event ordering, equal timestamps, data availability, initial history policy, and state updates. Distinguish historical memory from parameter training. *(Issue 3.1)*
*  [x] Choose initial training/supervision and anomaly-generation approaches from the literature. State what each label or generated example can establish. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [ ] Define chronological splits, held-out test material, preprocessing rules, development-label use, and model-selection boundaries. *(Issue 3.1)*
*  [x] Select primary/supporting metrics, credible comparisons, comparable input/tuning budgets, uncertainty approach, and one course-relevant real-world constraint. Agree with the instructor where required. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [ ] Agree a shared event format and scoring/evaluation interface for implementation. Record unresolved options as development experiments. *(Issue 3.3)*

**Done when:** the team can explain how the study isolates cross-relation learning and avoids future-information leakage. Reserve test material before model-guided exploration. Resolve details before their dependent experiments, not every possible design question now.
**Handoff:** one versioned protocol and interface specification for 04–06. Daily top-K, score calibration, and live deployment are not assumed.

#### Working record
*  Next action: complete Issue 3.1 (splits, ordering, scored population) and Issue 3.3 (canonical schemas and detector interfaces) to assemble the full protocol.
*  Output/evidence links: [r5.2 findings and selection](../../docs/data/02-Data-Feasibility.md) · [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md).
*  Decisions / open issues:
   - Settled in 3.2: Self-supervised objective formulation ($L_{\text{event}} + \lambda L_{\text{cross}}$), same-relation corruption ablation control, 5-tier baseline matrix (EdgeBank, MIDAS-R, tabular Isolation Forest, reference TGN, proposed CTDG), Average Precision as primary metric, and bounded daily analyst triage (Precision@$K$, Recall@$K$) with computational tracking (latency, memory, train time).
   - Open for 3.1 & 3.3: Exact chronological split boundaries, deterministic timestamp tie-breaking rules, canonical parquet table schema, and detector Python API contract.
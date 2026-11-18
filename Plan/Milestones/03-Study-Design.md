### 03 — Task and study design
**Status:** Complete — Issues 3.1, 3.2, and 3.3 complete | **Owner:** Project team | **Reviewer:** Project team

**Needs:** Findings from 01 + the team-reviewed [dataset selection](../../docs/milestones/02-Data-Feasibility.md) in 02 | **Updated:** 4 November 2026

**Goal:** define a fair, measurable experiment before substantial implementation.

**Main deliverable:** [M3 — Main study protocol](../../docs/milestones/03-Study-Design.md) is the self-contained guide. Supporting 03.1–03.3 documents follow it. The project owner agreed the taxonomy, endpoint/information/interface boundaries, deterministic primary daily ties and exact pilot construction on 4 November 2026. This agreement does not claim implementation correctness or instructor approval of the real-world constraint.

#### Work
*  [x] Define scored events, graph types/attributes, and normality assumptions. Decide whether one or both relation types receive scores. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Specify event ordering, equal timestamps, data availability, initial history policy, and state updates. Distinguish historical memory from parameter training. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Choose initial training/supervision and anomaly-generation approaches from the literature. State what each label or generated example can establish. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [x] Define chronological splits, held-out test material, preprocessing rules, development-label use, and model-selection boundaries. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Select primary/supporting metrics, credible comparisons, comparable input/tuning budgets, uncertainty approach, and one course-relevant real-world constraint. Agree with the instructor where required. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [x] Agree a shared event format and scoring/evaluation interface for implementation. Record unresolved options as development experiments. *(Completed in [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md))*

**Done when:** the team can explain how the study isolates cross-relation learning and avoids future-information leakage. Reserve test material before model-guided exploration. Resolve details before their dependent experiments, not every possible design question now.
**Handoff:** one versioned protocol and interface specification for 04–06. Daily top-K is retrospective evaluation with a shared budget of 50; score calibration and live deployment are not established.

#### Working record
*  Next action: Milestone 04 implements/verifies this contract, including replay-boundary guards, real-manifest propagation and evaluator/bootstrap alignment with deterministic primary ties. Keep expected random-tie results as supporting checks.
*  Output/evidence links: [r5.2 findings and selection](../../docs/milestones/02-Data-Feasibility.md) · [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md) · [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md) · [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md).
*  Decisions settled:
   - **Protocol & Semantics (3.1):** Both `SESSION_EVENT` and `DEVICE_EVENT` scored on unlabeled observed traffic; deterministic tie-breaking key `(timestamp, relation_id, action_id, raw_id)`; 7-day warmup prefix followed by 70% train / 15% validation / 15% test chronological splits; frozen-checkpoint prefix replay for validation and test; explicit empty-history representation and availability masks for absent cross-relation context; fixed pilot targets `[2010-01-09, 2010-03-09)` with original warmup and 70/30 pilot split; full 16-combination S/T/C/R framework, with later exclusions requiring defensible reasoning or evidence.
   - **Supervision & Comparisons (3.2):** Self-supervised objective ($`L = L_{\mathrm{event}} + \lambda L_{\mathrm{cross}}`$) using one shared scalar normality head ($`s_e = 1 - p_\theta(e \mid H)`$); separately accessible relation contexts before fusion; 4 ablation controls ($`\lambda=0`$ reference, target-matched same-relation corruption, shuffled-training, and inference disruption); 5-tier comparison matrix (EdgeBank, MIDAS-R, Isolation Forest, Reference CTDG, Proposed CTDG); pooled AP as primary metric; shared daily review budget ($`K=50`$), deterministic primary ties and expected random-tie sensitivity checks, with Macro/Micro Precision@K (0 on peaceful days with selected alerts) and Recall@K (defined on positive days) plus incident-level coverage; 3 seeds and 2,000 paired 7-day moving-block bootstrap replicates.
   - **Interface & Storage Spec (3.3):** Strict physical separation between the model-facing observed-event table and evaluator-only annotation table (`label`, `incident_ids`, `scenario_ids`); 6 explicitly scoped elapsed-time features (`elapsed_{user,computer,pair}_{session,device}_seconds`) with `has_prior_*` masks; sequential timestamp-group processing within batched `score_and_update(batch) -> np.ndarray`; standardized prediction Parquet and evaluation JSON schemas.

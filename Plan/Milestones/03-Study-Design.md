### 03 — Task and study design
**Status:** Complete — Issues 3.1, 3.2, and 3.3 complete | **Owner:** (Zahweh and Akrabih) | **Reviewer:** Project team  
**Needs:** Findings from 01 + the team-reviewed [dataset selection](../../docs/data/02-Data-Feasibility.md) in 02 | **Updated:** 29 October 2026  
**Goal:** define a fair, measurable experiment before substantial implementation.

#### Work
*  [x] Define scored events, graph types/attributes, and normality assumptions. Decide whether one or both relation types receive scores. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Specify event ordering, equal timestamps, data availability, initial history policy, and state updates. Distinguish historical memory from parameter training. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Choose initial training/supervision and anomaly-generation approaches from the literature. State what each label or generated example can establish. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [x] Define chronological splits, held-out test material, preprocessing rules, development-label use, and model-selection boundaries. *(Completed in [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md))*
*  [x] Select primary/supporting metrics, credible comparisons, comparable input/tuning budgets, uncertainty approach, and one course-relevant real-world constraint. Agree with the instructor where required. *(Completed in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md))*
*  [x] Agree a shared event format and scoring/evaluation interface for implementation. Record unresolved options as development experiments. *(Completed in [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md))*

**Done when:** the team can explain how the study isolates cross-relation learning and avoids future-information leakage. Reserve test material before model-guided exploration. Resolve details before their dependent experiments, not every possible design question now.  
**Handoff:** one versioned protocol and interface specification for 04–06. Daily top-K, score calibration, and live deployment are not assumed.

#### Working record
*  Next action: hand off protocol to Milestone 04 (`04 — Shared pipeline and baselines`) for data loader implementation, baseline adapters, and triage evaluator scripts.
*  Output/evidence links: [r5.2 findings and selection](../../docs/data/02-Data-Feasibility.md) · [03-1 Task and Splits](../../docs/protocol/03-1-Task-and-Splits.md) · [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md) · [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md).
*  Decisions settled:
   - **Protocol & Semantics (3.1):** Both `SESSION_EVENT` and `DEVICE_EVENT` scored; deterministic tie-breaking key `(timestamp, relation_id, action_id, raw_id)`; 7-day warmup prefix followed by 70% train / 15% validation / 15% test chronological splits; memory carried forward within epoch for fast early stopping; 11-type extended CTDG taxonomy ($T, C, S, R$); contiguous 2-month time-sliced pilot with all 2,000 users.
   - **Supervision & Comparisons (3.2):** Self-supervised objective formulation ($L_{\text{event}} + \lambda L_{\text{cross}}$); same-relation corruption ablation control; 5-tier baseline matrix (EdgeBank, MIDAS-R, tabular Isolation Forest, reference TGN, proposed CTDG); Average Precision (AP) as primary metric; bounded analyst daily triage capacity (Precision@$K$, Recall@$K$); external evaluator script permitted to use validation answer key for early stopping while models remain blind.
   - **Interface & Storage Spec (3.3):** Canonical Parquet table schema with pipeline-precomputed `role_id`, `dept_id`, and `time_delta`; chronological mini-batch NumPy array interface `score_and_update(batch) -> np.ndarray | dict[str, np.ndarray]` to eliminate GPU starvation; prediction artifact schema supporting decomposed interpretability scores (`score_struct`, `score_temp`, `score_context`, `score_cross`); zero-incident mathematical crash protection for daily precision reporting.
*  Remaining development experiments (Deferred to Milestones 04–05):
   - Dev Exp 1: History summary aggregation policy ($\mathcal{H}_{\neg r}^{<t}$).
   - Dev Exp 2: Negative sampling strategy for $L_{\text{cross}}$ (random vs. volume-matched swap).
   - Dev Exp 3: Score combination weighting and normalization rules.
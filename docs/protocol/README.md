# Study design and protocol

Protocol documents for Milestone 03 ([Task and study design](../../Plan/Milestones/03-Study-Design.md)). Decisions below were agreed by the project owner on 4 November 2026; implementation checks remain M4 work.

- **[M3 — Main study protocol](../milestones/03-Study-Design.md): start here.** Self-contained explanation of the goals, decisions, formulas, 16-combination taxonomy, data/label boundaries, comparisons, evaluation, interface, fixed pilot and later work.
- [03.1 — Task Definition, Stream Semantics, and Chronological Splits](03-1-Task-and-Splits.md): supporting detail on user/computer endpoints, individual-event scoring, the full 16-combination framework, strict earlier-history access, 7-day warmup, 70/15/15 chronological splits and the fixed January 9–March 9 pilot.
- [03.2 — Supervision, Comparisons, and Evaluation Protocol](03-2-Evaluation-and-Comparisons.md): supporting detail on losses, scalar scoring, matched controls, baselines, pooled AP, the shared daily budget (`K=50`), deterministic primary selection, supporting expected random-tie yield and paired temporal uncertainty.
- [03.3 — Shared Event Schema and Interface Specification](03-3-Interface-Spec.md): defines the separated observed-event and evaluator-only annotation schemas, 6 scoped elapsed-time features with availability masks, causal timestamp-group detector lifecycle (`fit`, `reset_state`, `update_state`, `score_and_update`), and output artifact schemas.

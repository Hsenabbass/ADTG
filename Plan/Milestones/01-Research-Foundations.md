# 01 — Research foundations and contribution

**Status:** Active — 1.1 awaiting teammate review | **Owner:** Unassigned | **Reviewer:** Unassigned
**Needs:** [Agreed direction](../README.md) | **Next review:** Set when assigned

**Goal:** explain what existing methods establish and what our cross-relation mechanism could add.

## Work

- [x] Review the supplied anomaly papers and accessible close methods; keep source versions and coverage limits in the [supporting notes](../../docs/research/01-1-Source-and-Reading-Audit.md).
- [x] Prepare a source-linked [comparison](../../docs/research/01-1-Detailed-Comparison.md): inputs/types, historical context, learning objective, anomaly score, evaluation, limitations, and usable code.
- [x] Classify cross-relation handling in the reviewed formulations. Do not treat typed inputs alone as our novelty.
- [x] Set coverage: ExpGraph reviewed in full; MuSK retained as preview-only (24 October 2026).
- [ ] Obtain a teammate's review and record corrections before closing 1.1.
- [ ] Draft a specific hypothesis: what dependency is missing, how might we learn it, and what comparison could reveal its value? Keep mechanism candidates provisional.

**Parallel work:** divide paper groups; one member can inspect implementations and dependencies. Reconcile everyone’s notes into the same comparison. Coordinate data assumptions with 02.

**Done when:** another teammate can explain the proposed difference and its closest alternatives. Remaining novelty doubts have a concrete next check; revise the idea if necessary.

**Handoff:** source-linked comparison and candidate hypothesis for 03/05. Read further as experiments expose new questions.

## Working record

- Next action: assign reviewer(s) to check the comparison, including ExpGraph paper/code differences and the AGDiff/AIT-ADS additions.
- Added-paper review: AGDiff covers static whole-graph anomaly generation; AIT-ADS covers alert data/analysis. Both are documented as supporting references, without selecting a generator or dataset.
- Output/evidence links: [1.1 paper comparison](../../docs/research/01-1-Detailed-Comparison.md) · [supporting notes](../../docs/research/01-1-Source-and-Reading-Audit.md).
- Decisions / open issues: THGNN is reviewed; GADY's arXiv/XJTU identities are documented separately. ExpGraph now has full-paper and code coverage; its ReadGraph extension relationship is confirmed. MuSK stays preview-only by project decision and does not block 1.1. Specific mechanism and novelty remain unverified; 1.2 has not been drafted.

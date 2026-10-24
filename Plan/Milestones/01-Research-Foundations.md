# 01 — Research foundations and contribution

**Status:** Active — 1.1 awaiting ExpGraph/MuSK full texts and teammate review | **Owner:** Unassigned | **Reviewer:** Unassigned
**Needs:** [Agreed direction](../README.md) | **Next review:** Set when assigned

**Goal:** explain what existing methods establish and what our cross-relation mechanism could add.

## Work

- [x] Review the supplied anomaly papers and accessible close methods; keep source versions and remaining full-text gaps in the [supporting notes](../../docs/research/01-1-Source-and-Reading-Audit.md).
- [x] Prepare a source-linked [comparison](../../docs/research/01-1-Detailed-Comparison.md): inputs/types, historical context, learning objective, anomaly score, evaluation, limitations, and usable code.
- [x] Classify cross-relation handling in the reviewed formulations. Do not treat typed inputs alone as our novelty.
- [ ] Resolve or explicitly scope remaining close-method coverage gaps; obtain a teammate's review before closing 1.1.
- [ ] Draft a specific hypothesis: what dependency is missing, how might we learn it, and what comparison could reveal its value? Keep mechanism candidates provisional.

**Parallel work:** divide paper groups; one member can inspect implementations and dependencies. Reconcile everyone’s notes into the same comparison. Coordinate data assumptions with 02.

**Done when:** another teammate can explain the proposed difference and its closest alternatives. Remaining novelty doubts have a concrete next check; revise the idea if necessary.

**Handoff:** source-linked comparison and candidate hypothesis for 03/05. Read further as experiments expose new questions.

## Working record

- Next action: obtain ExpGraph/MuSK full texts or record a justified team coverage decision; assign reviewer(s) to check the updated comparison.
- Output/evidence links: [1.1 paper comparison](../../docs/research/01-1-Detailed-Comparison.md) · [supporting notes](../../docs/research/01-1-Source-and-Reading-Audit.md).
- Decisions / open issues: THGNN is reviewed; GADY's arXiv/XJTU identities are documented separately. ExpGraph has code-based coverage; MuSK has preview-only coverage. Specific mechanism and novelty remain unverified; 1.2 has not been drafted.

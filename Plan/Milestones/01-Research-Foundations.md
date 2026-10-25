# 01 — Research foundations and contribution

**Status:** Active — 1.1 complete; 1.2 next | **Owner:** Unassigned | **Reviewer:** Team approved 1.1; 1.2 reviewer unassigned
**Needs:** [Agreed direction](../README.md) | **Next review:** Set when assigned

**Goal:** explain what existing methods establish and what our cross-relation mechanism could add.

## Work

- [x] Review the supplied anomaly papers and accessible close methods; keep source versions and coverage limits in the [code and source checks](../../docs/research/01-1-Code-and-Source-Checks.md).
- [x] Prepare a source-linked [paper review](../../docs/research/01-1-Paper-Review.md): inputs/types, historical context, learning objective, anomaly score, evaluation, limitations, and usable code.
- [x] Classify cross-relation handling in the reviewed formulations. Do not treat typed inputs alone as our novelty.
- [x] Set coverage: ExpGraph reviewed in full; MuSK retained as preview-only (24 October 2026).
- [x] Obtain team approval for 1.1 and record the outcome: approved as written, as reported on 25 October 2026 in the [completion record](../../docs/research/01-1-Paper-Review.md#issue-11-completion-record).
- [ ] Draft a specific hypothesis: what dependency is missing, how might we learn it, and what comparison could reveal its value? Keep mechanism candidates provisional.

**Parallel work:** divide paper groups; one member can inspect implementations and dependencies. Reconcile everyone’s notes into the same comparison. Coordinate data assumptions with 02.

**Done when:** another teammate can explain the proposed difference and its closest alternatives. Remaining novelty doubts have a concrete next check; revise the idea if necessary.

**Handoff:** source-linked comparison and candidate hypothesis for 03/05. Read further as experiments expose new questions.

## Working record

- Next action: assign an owner and reviewer for [1.2 — Main Hypothesis](https://github.com/Hsenabbass/ADTG/issues/1), using the approved comparison to draft a provisional distinction and test logic.
- Review outcome: the team approved [1.1 — Detailed Comparison](https://github.com/Hsenabbass/ADTG/issues/2) as written; approval reported on 25 October 2026. No corrections requested.
- Added-paper review: AGDiff covers static whole-graph anomaly generation; AIT-ADS covers alert data/analysis. Both are documented as supporting references, without selecting a generator or dataset.
- Output/evidence links: [1.1 paper review](../../docs/research/01-1-Paper-Review.md) · [code and source checks](../../docs/research/01-1-Code-and-Source-Checks.md).
- Decisions / open issues: THGNN is reviewed; GADY's arXiv/XJTU identities are documented separately. ExpGraph now has full-paper and code coverage; its ReadGraph extension relationship is confirmed. MuSK stays preview-only by project decision and does not block 1.1. Specific mechanism and novelty remain unverified; 1.2 has not been drafted.

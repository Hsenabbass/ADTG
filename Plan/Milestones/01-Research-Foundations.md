# 01 — Research foundations and contribution

**Team reading:** [Main milestone report](../../docs/milestones/01-Research-Foundations.md). Detailed issue evidence is linked there; this file tracks execution and acceptance.

**Status:** Ready — 1.1 and 1.2 closed; final milestone closure awaits teammate review | **Owner:** Not recorded | **Reviewer:** Project team (individual names not recorded)

**Needs:** [Agreed direction](../README.md) | **Approval reported:** 25 October 2026

**Goal:** explain what existing methods establish and what our cross-relation mechanism could add.

## Work

- [x] Review the supplied anomaly papers and accessible close methods; keep source versions and coverage limits in the [code and source checks](../../docs/research/01-1-Paper-Review.md#code-and-source-checks).
- [x] Prepare a source-linked [paper review](../../docs/research/01-1-Paper-Review.md): inputs/types, historical context, learning objective, anomaly score, evaluation, limitations, and usable code.
- [x] Classify cross-relation handling in the reviewed formulations. Do not treat typed inputs alone as our novelty.
- [x] Set coverage: ExpGraph reviewed in full; MuSK retained as preview-only (24 October 2026).
- [x] Obtain team approval for 1.1 and record the outcome: approved as written, as reported on 25 October 2026 in the [completion record](../../docs/research/01-1-Paper-Review.md#issue-11-completion-record).
- [x] Draft a [provisional hypothesis](../../docs/research/01-2-Main-Hypothesis.md): candidate mechanism, closest alternatives and a comparison that could test its value.
- [x] Review 1.2 as a team: approval reported on 25 October 2026; no corrections requested. Remaining novelty checks are recorded in the [hypothesis](../../docs/research/01-2-Main-Hypothesis.md#proposed-distinction-and-novelty-check).

**Parallel work:** divide paper groups; one member can inspect implementations and dependencies. Reconcile everyone’s notes into the same comparison. Coordinate data assumptions with 02.

**Done when:** another teammate can explain the proposed difference and its closest alternatives. Remaining novelty doubts have a concrete next check; revise the idea if necessary.

**Handoff:** source-linked comparison and candidate hypothesis for 03/05. Read further as experiments expose new questions.

## Working record

- Review addition (26 October 2026): [FusionITD](../../docs/research/01-1-Paper-Review.md#fusionitd) offers CERT graph/feature ideas and a window-level graph/text comparison. Teammates should review this addition before milestone closure.

- Next action: use the approved comparison and hypothesis in milestone 02's data-feasibility checks and milestone 03's study design; revisit novelty when the mechanism is specified.
- Review outcome: the team approved [1.1 — Detailed Comparison](https://github.com/Hsenabbass/ADTG/issues/2) as written; approval reported on 25 October 2026. No corrections requested.
- Review outcome: the team approved [1.2 — Main Hypothesis](https://github.com/Hsenabbass/ADTG/issues/1); approval reported on 25 October 2026. No corrections requested.
- Added-paper review: AGDiff covers static whole-graph anomaly generation; AIT-ADS covers alert data/analysis. Both are documented as supporting references, without selecting a generator or dataset.
- Output/evidence links: [1.1 paper review](../../docs/research/01-1-Paper-Review.md) · [code and source checks](../../docs/research/01-1-Paper-Review.md#code-and-source-checks) · [1.2 approved hypothesis](../../docs/research/01-2-Main-Hypothesis.md).
- Decisions / open issues: THGNN is reviewed; GADY's arXiv/XJTU identities are documented separately. ExpGraph now has full-paper and code coverage; its ReadGraph extension relationship is confirmed. MuSK stays preview-only by project decision and does not block 1.1. Issue 1.2 proposes a consistency objective as a candidate; its mechanism details, novelty and value remain unverified.

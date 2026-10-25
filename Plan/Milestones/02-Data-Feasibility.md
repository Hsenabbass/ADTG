# 02 — Data and resource feasibility

**Status:** Ready | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** [Project direction](../README.md) and the [approved hypothesis](../../docs/research/01-2-Main-Hypothesis.md) | **Next review:** Set when assigned

**Goal:** find a feasible initial dataset and two relation types with meaningful shared history.

## Issues

- [ ] [2.1 — Dataset and Relation Feasibility (#15)](https://github.com/Hsenabbass/ADTG/issues/15): inspect documentation and a small sample, starting with compatible AIT authentication/network releases as candidates. Record provenance, entities, relation meanings, attributes, timestamps, identity joins, duplicates and missing records. Trace several events to earlier other-relation activity, report coverage and sample scope, and propose a minimal event format. Detector sources/signatures do not automatically define graph relations.
- [ ] [2.2 — Labels, Resources, and Selection (#16)](https://github.com/Hsenabbass/ADTG/issues/16): check label meaning, unit and completeness across periods/scenarios/episodes; confirm access/license conditions and estimate storage/processing needs against available hardware. Combine these findings with 2.1 to make a team-reviewed proceed/change-candidate decision. Unlabeled does not mean normal; an early period is not automatically attack-free.

**Scope:** documentation and small samples, with inspection scripts only as needed. Dataset/relation pair remain open; model, history-policy and metric decisions follow in milestone 03. Full preprocessing and training come later.

**Coordination:** access/label/resource checks can run alongside 2.1; 2.2's final decision uses both issues. Assign an owner and a different reviewer before starting each issue.

**Output:** one short `docs/data/02-Data-Feasibility.md`, created when findings exist. Include source links, sample examples, event format, history coverage, label limits, resource estimate and selection decision; link supporting scripts if used.

**Done when:** the team reviews a justified dataset/relation-pair choice with meaningful shared history, documented label limitations and a workable resource estimate—or records why another option is needed.

**Handoff:** the feasibility document and supporting evidence for milestones 03/04.

## Working record

- Next action: assign owners/reviewers for 2.1 and 2.2, then inspect candidate releases and locate a small compatible sample.
- Output/evidence links: —
- Decisions / open issues: dataset, relation pair, labels, and resources remain open.

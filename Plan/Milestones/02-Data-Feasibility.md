# 02 — Data and resource feasibility

**Status:** Ready | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** [Agreed direction](../README.md) | **Next review:** Set when assigned

**Goal:** find a feasible initial dataset and two relation types with meaningful shared history.

## Work

- [ ] Inspect documentation and a small sample. AIT authentication/network interactions are candidates; verify release compatibility before joining sources.
- [ ] Identify entities, relation types, attributes, timestamps, shared identities/paths, duplicates, missing records, and usable earlier history.
- [ ] Trace a scored-event candidate to earlier events of the other relation type. Check several examples and measure coverage, rather than relying on one convincing case.
- [ ] Inspect labels: what is labeled, how completely, and at what unit? Count periods/scenarios/episodes as well as records. Unlabeled does not automatically mean normal.
- [ ] Check access/license conditions, storage, available hardware, and small-sample processing cost.

**Parallel work:** split data semantics/identity checks from label/resource checks. Discuss required fields with 01; defer full downloads and preprocessing until feasible.

**Done when:** the team selects a dataset/relation pair with documented limitations and a workable resource estimate—or records why another option is needed.

**Handoff:** sample records, provenance, coverage summary, proposed event schema, and constraints for 03/04.

## Working record

- Next action: inspect candidate releases and locate a small compatible sample.
- Output/evidence links: —
- Decisions / open issues: dataset, relation pair, labels, and resources remain open.

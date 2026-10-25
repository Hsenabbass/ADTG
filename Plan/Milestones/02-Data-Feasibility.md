# 02 — Data and resource feasibility

**Status:** Active — 2.1 approved; 2.2 pending | **Owner:** Codex (2.1 inspection); 2.2 unassigned | **Reviewer:** Teammates (2.1 approved); 2.2 unassigned
**Needs:** [Project direction](../README.md) and the [approved hypothesis](../../docs/research/01-2-Main-Hypothesis.md) | **Next review:** Set when 2.2 is assigned

**Goal:** find a feasible initial dataset and two relation types with meaningful shared history.

## Issues

- [x] [2.1 — Dataset and Relation Feasibility (#15)](https://github.com/Hsenabbass/ADTG/issues/15): expanded [findings and reproducible checks](../../docs/data/02-Data-Feasibility.md) were reviewed and approved by teammates on 26 October 2026. The report separates raw activity, detector notifications, graph relations and attack annotations; documents available scale and extension options; and measures shared history. DNS/web is a promising pilot; label coverage, resources and final selection remain for 2.2, with LANL as a larger alternative.
- [ ] [2.2 — Labels, Resources, and Selection (#16)](https://github.com/Hsenabbass/ADTG/issues/16): check label meaning, unit and completeness across periods/scenarios/episodes; confirm access/license conditions and estimate storage/processing needs against available hardware. Combine these findings with 2.1 to make a team-reviewed proceed/change-candidate decision. Unlabeled does not mean normal; an early period is not automatically attack-free.

**Scope:** release inventories, the compact ADS archive and selected raw samples, with inspection scripts only as needed. Distinguish corpus size from sampled event counts and proposed mappings from verified joins, including options beyond two relations. Dataset/relation pair remain open; model, history-policy and metric decisions follow in milestone 03. Full preprocessing and training come later.

**Coordination:** access/label/resource checks can run alongside 2.1; 2.2's final decision uses both issues. Assign an owner and a different reviewer before starting each issue.

**Output:** the shared [feasibility document](../../docs/data/02-Data-Feasibility.md), with available releases/scale, relation mappings and extension options, source examples and measured history coverage. Add label checks, resource estimates and the selection decision under 2.2.

**Done when:** the team reviews a justified dataset/relation-pair choice with meaningful shared history, documented label limitations and a workable resource estimate—or records why another option is needed.

**Handoff:** the feasibility document and supporting evidence for milestones 03/04.

## Working record

- Next action: assign 2.2 ownership/review and assess AIT's DNS/web and authentication/network options against labels/resources in 2.2, with LANL as an alternative.
- Output/evidence links: [feasibility document](../../docs/data/02-Data-Feasibility.md) · [expanded audit](../../docs/data/02-1-Dataset-Audit.json) · [audit script](../../docs/data/audit_ait_corpus.py). Earlier [sample checks](../../docs/data/02-1-Sample-Checks.json) and [script](../../docs/data/inspect_ait_sample.py) retain only their narrow demonstration scope.
- Decisions / open issues: measured ADS total is 2,655,821 alerts; the eight no-pcap archives total 6.44 GB compressed. Direct earlier mail/alert joins vary from 0% to 64.03% and concentrate on one host. One raw intranet service has earlier same-client/domain DNS context for 11,006/11,130 complete requests. Broader raw coverage, label usefulness, resources and final selection remain open; extra relation sources are documented with explicit verification limits.

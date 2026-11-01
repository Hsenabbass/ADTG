# 04 — Shared pipeline and baselines

**Status:** In progress — Issues 4.2 & 4.3 complete | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Initial protocol from 03 | **Next review:** Set when assigned

**Goal:** obtain trustworthy, reproducible baseline scores through a shared evaluation path.

## Work

- [ ] Implement a minimal path: source records → typed chronological events/splits → historical context → scores → metrics.
- [ ] Verify identity joins, duplicates, labels, same-time handling, score-before-update behavior, and absence of future-derived features.
- [x] Check metric calculations on small examples whose expected outcomes are understandable.
- [x] Implement/reuse the baselines selected in 03. Include simple and relevant established methods, with a fair non-graph comparison using the same underlying information.
- [ ] Save data/configuration/code versions, seeds, run commands, costs, and results. Investigate suspiciously good or poor results.

**Parallel work:** one member owns event processing; another owns baseline adapters; another owns evaluation checks. Settle interfaces first, then integrate on the same small sample. Ownership can be reassigned as tasks finish.

**Done when:** another member can reproduce a baseline run and trace a score/metric back to its inputs. A shared small-sample pipeline can unblock 05 while remaining baselines are completed.

**Handoff:** documented dataset/scoring interfaces, verified evaluation path, and baseline runs for 05/06.

## Working record

- Next action: execute Issue 4.1 (Canonical Data Pipeline) and Issue 4.4 (End-to-End Integration) on CERT r5.2.
- Output/evidence links: [04-2 Baselines and Detector Contract](../../docs/baselines/04-2-Baselines-and-Detector-Contract.md), [04-3 Evaluation and Provenance](../../docs/baselines/04-3-Evaluation-and-Provenance.md), [Milestone 04 Function Dictionary](../../docs/baselines/Milestone04_Function_Dictionary.md)
- Decisions / open issues: implementations follow 03; classical baselines (4.2) and tie-aware triage evaluator + block bootstrap (4.3) are implemented and verified on synthetic fixtures.
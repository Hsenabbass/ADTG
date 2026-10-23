# 04 — Shared pipeline and baselines

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Initial protocol from 03 | **Next review:** Set when assigned

**Goal:** obtain trustworthy, reproducible baseline scores through a shared evaluation path.

## Work

- [ ] Implement a minimal path: source records → typed chronological events/splits → historical context → scores → metrics.
- [ ] Verify identity joins, duplicates, labels, same-time handling, score-before-update behavior, and absence of future-derived features.
- [ ] Check metric calculations on small examples whose expected outcomes are understandable.
- [ ] Implement/reuse the baselines selected in 03. Include simple and relevant established methods, with a fair non-graph comparison using the same underlying information.
- [ ] Save data/configuration/code versions, seeds, run commands, costs, and results. Investigate suspiciously good or poor results.

**Parallel work:** one member owns event processing; another owns baseline adapters; another owns evaluation checks. Settle interfaces first, then integrate on the same small sample. Ownership can be reassigned as tasks finish.

**Done when:** another member can reproduce a baseline run and trace a score/metric back to its inputs. A shared small-sample pipeline can unblock 05 while remaining baselines are completed.

**Handoff:** documented dataset/scoring interfaces, verified evaluation path, and baseline runs for 05/06.

## Working record

- Next action: turn the agreed schema/interfaces into a minimal end-to-end run.
- Output/evidence links: —
- Decisions / open issues: implementations follow 03; no baseline library is fixed yet.

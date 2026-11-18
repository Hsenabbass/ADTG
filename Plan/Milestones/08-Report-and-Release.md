# 08 — Report, reproduction, and presentation

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  

**Needs:** Final evidence from 07; draft and document throughout | **Next review:** Set when assigned

**Goal:** deliver a coherent research study that another person can understand and reproduce.

Draft data/method notes, commands, contribution records and reproduction instructions during M4–M6. Check that instructions work as each runnable part is delivered. M8 finalizes results, claims, independent main-result reproduction and presentation after M7; its final dependency does not postpone all writing until then.

**Deferred from M4 (project-owner decision, 7 November 2026):** independent reproduction on another machine is performed here, near final release. M4 already passed local automated fresh-process/checkpoint checks and teammate review; no cross-machine reproduction has yet been claimed. Keep its recipe and artifacts available while M5/M6 proceed.

## Work

- [ ] Present a coherent mathematical account in the final paper: notation/definitions, assumptions, core pseudocode, objective/sampling derivations, correctness propositions and justified statistical/taxonomy reasoning. Use an appendix for longer proofs, tracing each claim back to its canonical issue evidence. Check consistency with the implemented/reproduced version and clearly separate proved conditional results, empirical findings and unproved future guarantees. Follow the [project-wide standard](../../docs/DOCUMENTATION.md#mathematical-specification-and-evidence); develop these materials throughout earlier milestones rather than inventing the theory at release.

- [ ] Write a paper-style report: problem, related work, method, protocol, results, analysis, limitations, and conclusions. Match every claim to evidence.
- [ ] Document setup, data access/provenance, preprocessing/splits, dependencies, seeds/configurations, execution commands, outputs, and appropriate checkpoints.
- [ ] Have a teammate independently reproduce a frozen final main result and a representative baseline on another machine from the instructions. Name the teammate and record date, hardware/software/package versions, source checksums, split membership, exact code/settings/seeds, commands, metric/score comparisons, tolerances and resource requirements. Use the retained [4.4 recipe](../../docs/baselines/04-4-Integration-and-Runs.md#independent-teammate-reproduction--m8) as a starting point, updated for M6's final selected baseline. Keep data local, fix missing instructions and record any numerical/hardware differences; do not retune from final test outcomes.
- [ ] Address relevant responsible-ML issues with study evidence: interpretability, privacy/leakage, robustness, and human oversight.
- [ ] Prepare the final presentation and member contribution record. Check the [course requirements](../../Guidelines/Project%20Regulations.pdf), instructor guidance, and actual deadlines; include other required deliverables.

**Parallel work:** divide manuscript sections, repository/reproduction, and figures/presentation. Cross-review; every member should understand the overall method and results, not only their assigned part.

**Done when:** the main result is reproducible within documented constraints, claims/limitations are consistent across artifacts, and course deliverables are complete.

**Handoff:** final repository, report, presentation, and contribution evidence.

## Working record

- Next action: start short method/data notes as earlier milestones produce evidence; finalize after 07.
- Output/evidence links: —
- Decisions / open issues: confirm final format, deadlines, and reproduction budget.

# 07 — Analysis and extension decisions

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  

**Needs:** Results from 06; investigate pilot failures earlier as needed | **Next review:** Set when assigned

**Goal:** explain what the controlled evaluation establishes and choose justified follow-up work.

Investigate development failures during M5/M6 rather than waiting for this milestone. M7 consolidates final evidence from M6.4 into claims, limitations and extension decisions. Changes prompted by held-out results are new exploratory work, not another hidden tuning round on the same test set. Extensions are optional and must not delay the core M8 delivery.

## Work

- [ ] Audit mathematical claims against their exact assumptions, derivations/proofs or applicable cited results, implementation evidence and empirical scope under the [project-wide standard](../../docs/DOCUMENTATION.md#mathematical-specification-and-evidence). For any extension, state which definitions/invariants still hold and which need new arguments; new relation types or probabilistic guarantees require a precise new question and justified assumptions. Do not retrofit guarantees from final test outcomes.

- [ ] Map each proposed claim to its supporting/contradicting evidence. Separate no benefit, insufficient evidence, and implementation failure.
- [ ] Inspect representative successes/errors and relevant historical dependencies. Examine alternative explanations: volume, identities, labels, sampling artifacts, or drift.
- [ ] Check which findings vary by relation type, time, or scenario. Distinguish anomaly detection from recovery of known attacks and avoid interpreting scores as calibrated probabilities or causal explanations.
- [ ] Summarize limitations, computational trade-offs, and practical score-use options supported by the evidence.
- [ ] If M6 finds a substantial runtime bottleneck, decide whether a larger optimization is worth a separate extension. Use the [M6 profiling evidence](../../docs/evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) to identify the cost and define the equivalence or quality checks before changing the implementation.
- [ ] Decide: finish the two-relation study, revisit a specific earlier milestone, or attempt one justified extension.

**Possible extensions:** more relation types, robust history/memory, calibration/false-alert control, or further datasets/domains. Each needs a question, owner, budget, comparison, and its own completion condition before work starts. Protect the core report/reproduction effort.

**Parallel work:** divide error-case groups and cost/robustness analysis; reconcile interpretations together. Extend only where resources and evidence justify it.

**Done when:** the team agrees on defensible conclusions, explicit limits, and whether any follow-up is necessary.

**Handoff:** claim/evidence summary, cases, limitations, and extension decision for 08. Extensions repeat the relevant design/development/evaluation steps.

## Working record

- Next action: explain the most consequential findings from 06.
- Output/evidence links: —
- Decisions / open issues: extension choices wait for held-out evidence.

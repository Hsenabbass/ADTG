# 07 — Analysis and extension decisions

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Results from 06; investigate pilot failures earlier as needed | **Next review:** Set when assigned

**Goal:** explain what version 1 establishes and choose justified follow-up work.

## Work

- [ ] Map each proposed claim to its supporting/contradicting evidence. Separate no benefit, insufficient evidence, and implementation failure.
- [ ] Inspect representative successes/errors and relevant historical dependencies. Examine alternative explanations: volume, identities, labels, sampling artifacts, or drift.
- [ ] Check which findings vary by relation type, time, or scenario. Distinguish anomaly detection from recovery of known attacks and avoid interpreting scores as calibrated probabilities or causal explanations.
- [ ] Summarize limitations, computational trade-offs, and practical score-use options supported by the evidence.
- [ ] Decide: finish version 1, revisit a specific earlier milestone, or attempt one justified extension.

**Possible extensions:** more relation types, robust history/memory, calibration/false-alert control, or further datasets/domains. Each needs a question, owner, budget, comparison, and its own completion condition before work starts. Protect the core report/reproduction effort.

**Parallel work:** divide error-case groups and cost/robustness analysis; reconcile interpretations together. Extend only where resources and evidence justify it.

**Done when:** the team agrees on defensible conclusions, explicit limits, and whether any follow-up is necessary.

**Handoff:** claim/evidence summary, cases, limitations, and extension decision for 08. Extensions repeat the relevant design/development/evaluation steps.

## Working record

- Next action: explain the most consequential findings from 06.
- Output/evidence links: —
- Decisions / open issues: extension choices wait for version 1 evidence.

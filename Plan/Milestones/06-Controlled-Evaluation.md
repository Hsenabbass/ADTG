# 06 — Controlled evaluation

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** Validated baselines and model from 04 + 05 | **Next review:** Set when assigned

**Goal:** determine whether explicit cross-relation learning improves detection and justifies its cost.

## Work

- [ ] Finalize the experiment matrix and resource budget: established baselines, reference model, proposed mechanism, and targeted ablations. Separate added information, graph structure, and the explicit learning mechanism's benefit.
- [ ] Make comparison inputs, history access, splits, and tuning effort consistent or disclose restrictions. Perform selection on development data.
- [ ] Before final testing, record selected variants/settings, metrics, repetitions, and analysis choices. Keep exploratory results distinct from final evaluation.
- [ ] Run comparisons with appropriate repetitions/uncertainty analysis and runtime/memory measurements. Preserve failed runs and explain exclusions.
- [ ] Link results to exact data, code, configuration, and checkpoint versions. Investigate failures without repeatedly tuning against final test outcomes.

**Parallel work:** divide run groups after agreeing a common configuration/results format. A reviewer checks comparability and anomalies in run outputs before aggregation.

**Done when:** the agreed comparisons are complete or their omissions are justified, and every reported result is traceable. Results need not support the hypothesis.

**Handoff:** results, uncertainty, costs, and unresolved observations for 07/08. If results trigger new development, document it and seek fresh held-out evaluation where feasible.

## Working record

- Next action: define the bounded experiment matrix from 03–05.
- M4 handoff: baseline development runs and verified bootstrap/seed-summary tools do not constitute final research comparisons. M6 owns real held-out scoring and final model/control comparisons, using M3's settled metrics, deterministic primary daily ties, three seeds and 2,000 paired day-block replicates (7-day primary; 1-/14-day sensitivities). Freeze settings/checkpoints before test access; do not refit on validation.
- Output/evidence links: —
- Decisions / open issues: exact runs follow the selected method and data.

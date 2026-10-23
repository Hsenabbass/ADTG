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
- Output/evidence links: —
- Decisions / open issues: exact runs follow the selected method and data.

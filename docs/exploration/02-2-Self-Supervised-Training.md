# 2.2 — Self-supervised training

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Ask which objectives teach the detector useful distinctions using observations as training signals. Use the M1 reproductions and relation-specific errors to choose the behaviors to probe. [M2 report](../milestones/02-Component-Exploration.md)

## Scope and method

Consider ordinary event contrasts, context or next-event prediction, and cross-relation alignment objectives. For each candidate, define the training target, what the model can observe, how examples and alternatives are generated, how losses are aggregated, and how the trained detector scores an observed event. Specify the sampling distribution or deterministic policy. Identify when a synthetic alternative could plausibly occur in genuine data.

For contrastive trials, measure which targets and alternative kinds contribute by focal relation and endpoint role. For an R contrast, check donor eligibility, causal availability, treatment of empty histories, and how the model can distinguish the replacement. Keep ordinary evidence and training settings matched within R-on/R-off comparisons. Keep incident labels with the evaluator.

## Evidence and completion

Use small controlled probes to test whether an objective can distinguish the intended change. If the proposal merits a development run, report contrast coverage, ranking and case changes at the shared default budget, and cost. Distinguish evidence about learning the training exercise from evidence about detecting annotated events.

Hand M3 a short list of objectives and sampling policies, the behaviors each can support, and the changes that should be tested separately. Objective choices, implementation, and review are pending.

# 2.2 — Self-supervised training

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Ask which objectives teach the detector useful distinctions using observations as training signals. Use the M1 reproductions and relation-specific errors to choose the behaviors to probe. [M2 report](../milestones/02-Component-Exploration.md)

## Scope and method

Consider ordinary event contrasts, context or next-event prediction, and cross-relation alignment objectives. For each candidate, define the training target, what the model can observe, how examples and alternatives are generated, how losses are aggregated, and how the trained detector scores an observed event. Specify the sampling distribution or deterministic policy. Identify when a synthetic alternative could plausibly occur in genuine data.

For contrastive trials, measure which targets and alternative kinds contribute by focal relation and endpoint role. For an R contrast, check donor eligibility, causal availability, treatment of empty histories, and how the model can distinguish the replacement. Keep ordinary evidence and training settings matched within R-on/R-off comparisons. Keep incident labels with the evaluator.

## Proposed self-training idea — Isolation Graph

Can a Temporal Graph Network (TGN) learn which event histories are easy to isolate, and does learning across relation types help it find more cases? Fit random trees on earlier, unlabeled events. Each split asks a question about the event’s graph history. Unusually short paths give the direct trees’ anomaly score. Use their branch decisions as training targets for the TGN. [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17)

- **Ordinary exercise.** For a file access, predict which side of a random cutoff contains the time since the same user last accessed a file on that machine.
- **Cross-relation exercise (R).** For that same access, predict which side contains the time since the user last logged on to that machine. Withhold the value that directly answers each question. Use the same model inputs and training budget when comparing ordinary training alone with ordinary training plus R.

**Formalize the design before implementation.** Define the allowable questions, what the model sees at arrival, how it handles missing history, and how predicted paths become a score. Express the rules in terms of endpoint roles and relation types so a new dataset can supply its own schema and clock. Work through two examples with equally frequent activities but different cross-relation timing. State which should score higher, why, and when the evidence is insufficient to distinguish them. [Fixed history design](02-1-Preprocessing.md#evidence-at-arrival)

**Decision.** On later dates, compare the learned score with the direct trees, the existing TGN and the 32-neighbor baseline. Advance it as a detector if it repeatedly improves case recall at 50 alerts per source day across dates and initializations. A weak queue result can still answer a research question. If R distinguishes the timing examples but only ties the direct trees in the queue, record what it learned and where that learning added review value, if anywhere. [Validator baseline](02-3-Validator.md#m3-handoff)

## Evidence and completion

Use small controlled probes to test whether an objective can distinguish the intended change. If the proposal merits a development run, report contrast coverage, ranking and case changes at the shared default budget, and cost. Distinguish evidence about learning the training exercise from evidence about detecting annotated events.

Hand M3 a short list of objectives and sampling policies, the behaviors each can support, and the changes that should be tested separately. Objective choices, implementation, and review are pending.

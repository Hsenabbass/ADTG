# 2.2 — Self-supervised training

## M3 training handoff

M2.2 keeps the default TGN R, two tested variations on its training objective, and one proposed objective. R is the exercise that teaches the Temporal Graph Network (TGN) to recognize mismatched history across relation types. The three tested methods use the same ordinary training examples, chronological replay and scoring head.

### Default TGN R

Use the recorded binary R-on recipe (`standard-r`) as the reference. Alongside the ordinary training exercise, the TGN learns to distinguish a genuine event history from one in which a history block from another relation has been replaced. Only genuine observations update memory.

### Paired R

For the same event, train the TGN to score its genuine history as more compatible than its substituted history (`r-rank`). This was the strongest candidate for reaching distinct cases. Across three CERT development weeks and three initializations, mean case recall at 50 alerts per source day rose from 24.23% with default TGN R to 34.35%.

### Anchored conditional R

Keep 75% of the default binary R loss. Give the remaining 25% to a paired comparison that adjusts for how much the substituted history stands out on its own (`anchored-r-interaction`). This candidate improved labeled event hits and mean average precision over the default at each of the three initializations. Mean case recall was 31.22%. Neither this method nor paired R consistently reached more cases on the separate March CERT period.

The local evidence index `runs/m2-objective-reviews/m3-training-handoff.json` records the checkpoints, scores and replay hashes for these comparisons. The [M2.3 validator](02-3-Validator.md#m3-handoff) supplies the standalone review baseline.

## Proposed self-training idea — Isolation Graph

Can a Temporal Graph Network (TGN) learn which event histories are easy to isolate, and does learning across relation types help it find more cases? Fit random trees on earlier, unlabeled events. Each split asks a question about the event’s graph history. Unusually short paths give the direct trees’ anomaly score. Use their branch decisions as training targets for the TGN. [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17)

- **Ordinary exercise.** For a file access, predict which side of a random cutoff contains the time since the same user last accessed a file on that machine.
- **Cross-relation exercise (R).** For that same access, predict which side contains the time since the user last logged on to that machine. Withhold the value that directly answers each question. Use the same model inputs and training budget when comparing ordinary training alone with ordinary training plus R.

**Formalize the design before implementation.** Define the allowable questions, what the model sees at arrival, how it handles missing history, and how predicted paths become a score. Express the rules in terms of endpoint roles and relation types so a new dataset can supply its own schema and clock. Work through two examples with equally frequent activities but different cross-relation timing. State which should score higher, why, and when the evidence is insufficient to distinguish them. [Fixed history design](02-1-Preprocessing.md#evidence-at-arrival)

**Decision.** On later dates, compare the learned score with the direct trees, the existing TGN and the 32-neighbor baseline. Advance it as a detector if it repeatedly improves case recall at 50 alerts per source day across dates and initializations. A weak queue result can still answer a research question. If R distinguishes the timing examples but only ties the direct trees in the queue, record what it learned and where that learning added review value, if anywhere. [Validator baseline](02-3-Validator.md#m3-handoff)

# 5.5 — Correctness, shortcuts and taxonomy probes

[Issue #35](https://github.com/Hsenabbass/ADTG/issues/35) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 26 November 2026. **Status:** Local verification complete. The project owner accepted 5.5 and closed #35 on 25 November 2026. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Verify the design invariants and test whether the scorer can learn a pairing when either history alone is uninformative. The results distinguish the logic of the controlled fixture, what the trained model achieved, and what the taxonomy probes establish. [Design](05-1-Design-and-Development-Contract.md) · [Swap checks](05-4-Cross-Relation-Objective-and-Controls.md)

## Test the pairing directly

The current event is a device connection in every case. In each history, there are two past events, an opening action (Logon or Connect) and its closing action (Logoff or Disconnect). Place them at the same two earlier times in both histories. Let A mean the later action opens and B mean it closes. The two observed targets have A with A or B with B. Use the production donor sampler to swap the session histories, giving A with B and B with A.

| Earlier device history | Earlier session history | Fixture outcome |
|---|---|---|
| A | A | Match |
| B | B | Match |
| A | B | Swap |
| B | A | Swap |

Each pattern appears once on each side. The test compares the complete visible fields for each history as multisets, including the current event with the device block. The two labels also agree on elapsed times, action totals, counts, empty groups, scope layout and attributes. Renaming the graph nodes preserves the visible inputs exactly. During the separate score check the two earlier edge ages change from 67 and 7 minutes to 70 and 9 minutes, with the same ages in all four cases. An unrelated earlier device event supplies a valid timestamp for the ordinary T exercise. Its pair has no session history and cannot supply an accepted R replacement.

**Conditional argument.** Let $x_i$ and $y_i$ be the complete visible device and session blocks for pattern $i$, with the current-event fields fixed. Each block appears once per class, so any deterministic single-history scorer gives the same multiset of scores to matches and swaps. For an additive scorer $`g(x,y)=a(x)+b(y)`$, both classes also have equal total scores:

```math
g(x_1,y_1)+g(x_2,y_2)=g(x_1,y_2)+g(x_2,y_1).
```

Strict separation would require one total to exceed the other. The fitted-model check fixes one relation block at a time and verifies equal score multisets within 0.0000001. Disabling direct age or action fields makes the two orders indistinguishable on this fixture, causing the sampler to reject the invisible replacements. [Balanced and masked probes](../../tests/test_one_hop_probes.py)

```text
build two genuine observed targets at the same cutoff
stage their R replacements by exchanging the two eligible session histories
check equality of each history's visible input distribution across the two classes
fit on the two observed targets using the production trainer
restore each diagnostic checkpoint and score four rebuilt inputs at fresh edge ages
record genuine minus swap logits and whether both genuine cases outrank both swaps
repeat scoring with each history held constant to verify each single-history control
repeat learning with the edge cue fixed and only the real scoring head trainable
```

## Learning results

**End-to-end training missed the pairing.** The production trainer used all three event exercises, R weight 0.5, and two usable R pairs per optimizer step. Each synthetic epoch made one update on the same two targets. At the last checked point for every seed, one match had lower compatibility than its own swap. Each margin is the genuine logit minus the corresponding swapped logit. Both must be positive for both individual pairs to rank correctly.

| Seed | Final diagnostic epoch | Genuine-minus-swap margins | Strict separation |
|---|---:|---:|---|
| 42 | 1,024 | +0.0149, −0.0143 | No |
| 43 | 512 | +0.0087, −0.0087 | No |
| 44 | 512 | +0.0179, −0.0179 | No |
| 45 | 512 | +0.0032, −0.0032 | No |

**The scoring head learned when the cue was supplied.** A separate test fixed the edge encoder and trained only the scoring head for 192 R-only updates at learning rate 0.001. For each edge, let $a$ denote its log-scaled age and $c$ indicate a closing action. The first encoded coordinate was the positive part of $`8(0.4-a)-16c`$. On the fixture's ages, only a recent opening activates that coordinate. Averaging preserves the cue, and the head learns which session and device cues go together. [Representability argument](05-1-Design-and-Development-Contract.md#formal-contract-and-verification)

Before training the head, the two margins were −0.0321 and +0.0252. On the fresh cases, they rose to +0.1867 and +0.2815. The anomaly scores were 0.472 and 0.464 for the matches, and 0.518 and 0.534 for the swaps. This gives a positive result when the cue is provided. The end-to-end test still leaves open why optimization missed it.

In exploratory seed-42 fits on the same four patterns, training the whole network with only the R penalty still missed at least one pairing at both 192 and 512 steps, using AdamW with its default decay and learning rates 0.001, 0.003 and 0.01. Two exploratory 192-update head-only fits with the fixed cue and AdamW's default decay separated the pairs at learning rates 0.001 and 0.003. The reproduced test above uses the project's matrix and bias decay policy. These synthetic diagnostics leave the proposed model and CERT settings as approved.

## Integrated correctness and taxonomy checks

| Claim | Local evidence and limits |
|---|---|
| **5.5-C1 · Strict prefix** | With canonical groups and genuine commits, the [scan oracle](../../tests/test_one_hop.py) checks dense pairs, time ties, masks and count boundaries. A 257-target group uses one earlier prefix and one optimizer update. Perturbing same-time or future rows leaves the target's frozen score unchanged. Separate and batched scoring agree within 0.0000001. The detector rejects labeled input. |
| **5.5-C2 · Training and replay** | [5.3](05-3-Reference-Training-and-Checkpoints.md#correctness-and-evidence) checks gradients, chunk agreement, rollback and reload. [5.4](05-4-Cross-Relation-Objective-and-Controls.md#correctness-and-limits) checks both swap directions, genuine state, and failed-donor cases. Synthetic test rows require the genuine validation prefix. |
| **5.5-C3 · Pairing** | The equal-multiset and equal-sum arguments apply to the balanced fixture. The learning results above evaluate the full scorer under that setup. |
| **5.5-C4 · Taxonomy** | The independent predicates below have synthetic witnesses for each complete binary combination. Their construction leaves independence, identifiability and CERT occurrence open. |

The [5.4 replay check](05-4-Cross-Relation-Objective-and-Controls.md#local-evidence) found large recency differences in some accepted swaps. A separate fixture shows that flipping a Connect can produce the same visible input as a genuine Disconnect at the same time. Both recorded rows enter history. The prevalence of that training-label ambiguity on CERT is unmeasured. Direct S/T switches can also leave indirect structural and temporal cues in retrieval and recent-edge selection.

## Taxonomy rules and witnesses

The taxonomy uses four diagnostic predicates evaluated against a stated reference. The proposed detector produces one score. A predicate that cannot be evaluated returns unknown. A defined predicate that fails returns false. For the T/C/R reference tables, smooth an outcome with count $k$ among $N$ observations and $B$ possible outcomes as $`(k+1)/(N+B)`$. Require at least 32 observations per applicable reference group. Use fixed tables for synthetic fixtures and training-only tables for any later descriptive use on CERT.

| Flag | Criterion | Unknown when |
|---|---|---|
| S | Each endpoint has appeared in the target relation's strict prefix and the exact ordered pair has never appeared. | Either endpoint lacks support in that relation. |
| T | The mass of the source hour of week for this user and relation is below 1/336. Use 168 clock bins. | The reference or clock bin is unavailable. |
| C | The action's mass given relation, initial role and department is below 0.10. Use two possible actions. | Attributes or sufficient reference support are unavailable. |
| R | Use the latest strictly earlier other-relation event on the exact pair. Condition the C group on that earlier action and its lag bin (up to 1 h, over 1 h through 24 h, or over 24 h). Flag when the conditional action mass is below half the corresponding mass in the C group restricted to records with defined other-pair context. | Context or attributes are unavailable, the latest tied events disagree on action, or either reference group lacks support. |

For example, if a Connect action has marginal mass 0.40 in the eligible context group and conditional mass 0.002 after a recent Logoff, R is true. C can be false when the broader group also treats the action as common. These are descriptive thresholds. Probe flags stay outside model input, training, scoring and checkpoint selection. [Predicate code](../../src/eval/dependency_probes.py)

| S/T flags | Neither C nor R | C | R | Both C and R |
|---|---|---|---|---|
| Neither S nor T | ∅ | C | R | CR |
| S | S | SC | SR | SCR |
| T | T | TC | TR | TCR |
| Both S and T | ST | STC | STR | STCR |

Each cell has a tested synthetic witness. The S-only witness uses an unfamiliar pair with a familiar action. In another case, reversing two other-relation actions changed R while leaving the other flags fixed. Moving that target an hour later changed both T and R through the lag bin. Recompute all flags after a coupled change. [Taxonomy fixtures](../../tests/test_dependency_probes.py)

## Reproduce the checks

The focused model and taxonomy checks had 58 passes. The full suite at 5.5 had 222 passes and two Apple GPU-access skips. Use `-s` to print the pairing results.

```sh
python -B -m pytest -q -s -p no:cacheprovider tests/test_one_hop_probes.py tests/test_dependency_probes.py tests/test_one_hop.py tests/test_one_hop_training.py tests/test_one_hop_cross_objective.py
python -B -m pytest -q -p no:cacheprovider
python3 -B tools/check_docs.py --self-test
```

These results support the correctness checks needed for the [5.6 mechanics pilot](05-6-Pilots-and-M6-Handoff.md). The missed pairing remains open for learning and comparison work. CERT ranking quality and the effect of R on it remain empirical questions.

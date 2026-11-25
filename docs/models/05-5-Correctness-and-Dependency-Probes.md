# 5.5 — Correctness, shortcuts and taxonomy probes

[Issue #35](https://github.com/Hsenabbass/ADTG/issues/35) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 25 November 2026. **Status:** Version 2 checks complete locally. The project owner accepted 5.5 on 25 November 2026, and issue #35 is closed. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Check the implementation against the approved design and test whether the trained scorer can distinguish a synthetic pairing when either history alone is uninformative. Start with the paired example, then read the outcomes, the rest of the checks, and the limits. [Current 5.1 contract](05-1-Design-and-Development-Contract.md) · [5.4 checks and coverage](05-4-Cross-Relation-Objective-and-Controls.md)

## Test the pairing directly

The current event is a device connection in every case. In each history, there are two past events, an opening action (Logon or Connect) and its closing action (Logoff or Disconnect). Place them at the same two earlier times in both histories. Let A mean the later action opens and B mean it closes. The two observed targets have A with A or B with B. Use the production donor sampler to swap the session histories, giving A with B and B with A.

| Earlier device history | Earlier session history | Fixture outcome |
|---|---|---|
| A | A | Match |
| B | B | Match |
| A | B | Swap |
| B | A | Swap |

Each pattern appears once on each side. The test compares the complete visible fields for each history as multisets, including the current event with the device block. The two labels also agree on elapsed times, action totals, counts, empty groups, scope layout and attributes. Renaming the graph nodes preserves the visible inputs exactly. During the separate score check the two earlier edge ages change from 67 and 7 minutes to 70 and 9 minutes, with the same ages in all four cases. An unrelated earlier device event supplies a valid timestamp for the ordinary T exercise. Its pair has no session history and cannot supply an accepted R replacement.

For a scorer that reads only one history, each score it can give a match also appears on a swap because the two sides contain the same input multiset. The same argument rules out a current-event shortcut here. Even a score formed by adding two independent history scores cannot put both matches strictly ahead of both swaps. Its two match scores and its two swap scores have the same sum. The test also feeds the fitted model the same fixed block for one relation at a time. In each intervention, the two classes' scores agree as multisets within 0.0000001. Removing the direct age or action fields makes the two action orders indistinguishable on this fixture and the production sampler rejects them as invisible replacements. [Balanced and masked probes](../../tests/test_one_hop_probes.py)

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

## What learned and what did not

**Ordinary end-to-end training missed the pairing on this fixture.** The probe uses the production trainer with all three event exercises, the starting R weight of 0.5 and two usable R pairs in every optimizer step. It makes one update per synthetic epoch. These are repeated diagnostic updates on two targets, with neither CERT training nor changes to its pilot settings. At the last checked point for each seed, one match received lower compatibility than its own swap. The margins below are genuine logit minus its swapped logit. Both must be positive for both individual pairs to rank correctly.

| Seed | Final diagnostic epoch | Two margins | Both correct pairs ranked ahead of both swaps |
|---|---:|---:|---|
| 42 | 1,024 | +0.0149, −0.0143 | No |
| 43 | 512 | +0.0087, −0.0087 | No |
| 44 | 512 | +0.0179, −0.0179 | No |
| 45 | 512 | +0.0032, −0.0032 | No |

**The scoring head learned with the order cue supplied.** To check whether the problem was representable, a separate test fixed the existing edge network to expose whether an opening action was the recent one, then trained only the original scoring head for 192 R-only updates at learning rate 0.001. The head still had to learn which two cues go together. An opening edge activates the first unit with the positive part of eight times the difference between 0.4 and its log age. A closing edge subtracts an additional 16 before clipping. With the ages in the fixture, only a recent opening can activate the unit. Averaging preserves this distinction. The construction in [5.1](05-1-Design-and-Development-Contract.md#e--formal-contract-and-verification) shows how two hidden units can compare those cues by taking their absolute difference.

Before training the head, the two margins were −0.0321 and +0.0252. On the fresh cases, they rose to +0.1867 and +0.2815. The anomaly scores were 0.472 and 0.464 for the matches, and 0.518 and 0.534 for the swaps. This gives a positive result when the cue is provided. The end-to-end test still leaves open why optimization missed it.

In exploratory seed-42 fits on the same four patterns, training the whole network with only the R penalty still missed at least one pairing at both 192 and 512 steps, using AdamW with its default decay and learning rates 0.001, 0.003 and 0.01. Two exploratory 192-update head-only fits with the fixed cue and AdamW's default decay separated the pairs at learning rates 0.001 and 0.003. The reproduced test above uses the project's matrix and bias decay policy. These synthetic diagnostics leave the proposed model and CERT settings as approved.

## Integrated correctness and taxonomy checks

| Claim | Local evidence and limits |
|---|---|
| 5.5-V2-C1. History is strictly earlier, conditional on canonical groups and genuine commits. | The [5.2 scan oracle](../../tests/test_one_hop.py) covers dense pairs, time ties, masks and the count-window boundary. A 257-target group reads one unchanged prefix and makes one optimizer update. Independently changing same-time and future rows leaves the target's frozen score unchanged. Separate and batched scoring agree within 0.0000001. Labels are rejected at the detector boundary. |
| 5.5-V2-C2. Each task uses its eligible examples and the swap changes only the intended input. | [5.3](05-3-Reference-Training-and-Checkpoints.md#correctness-and-evidence) checks loss gradients, block/chunk agreement, failure rollback and frozen checkpoint reload. [5.4](05-4-Cross-Relation-Objective-and-Controls.md#correctness-and-limits) checks both swap directions, unchanged observed history, missing-donor handling and coverage. Artificial test rows require the earlier validation prefix. |
| 5.5-V2-C3. A score using a single history cannot discriminate in the balanced fixture. | Equal input multisets give equal score multisets for any deterministic single-history function. For an additive score with both branches read independently, adding the two match scores gives the same sum as adding the two swap scores. Strict separation would contradict that equality. The four cases test the input equalities and the single-history interventions. |
| 5.5-V2-C4. Dimensions can overlap and missing evidence can leave their flags unknown. | The [model-independent taxonomy probes](../../tests/test_dependency_probes.py) still verify witnesses for all 16 defined combinations using the same direct-scan [predicate code](../../src/eval/dependency_probes.py). Their table and definitions follow below. Those witnesses use an explicit synthetic reference population. They do not assert independence or that those flags can be assigned to CERT incidents. |

Two shortcuts or ambiguities remain possible in ordinary data. The [5.4 replay check](05-4-Cross-Relation-Objective-and-Controls.md#local-evidence) showed that the accepted volume bins can leave large recency differences between observed and replacement histories. A separate V2 fixture shows that flipping a Connect can produce the same visible input as a recorded Disconnect at the same timestamp. Both recorded rows still enter observed history. This is a possible ambiguity of the training labels generated by the approved sampler. Its prevalence on CERT has not been measured. Also, a direct S or T field switch still allows graph retrieval and recent-edge selection to carry indirect information, as specified in 5.1.

## Reproduce the checks

The focused 5.2–5.5 and historical taxonomy run had 58 passes. The full local suite had 222 passes and two skips for Apple GPU access. The Version 2 pairing results print with `-s`.

```sh
python -B -m pytest -q -s -p no:cacheprovider tests/test_one_hop_probes.py tests/test_dependency_probes.py tests/test_one_hop.py tests/test_one_hop_training.py tests/test_one_hop_cross_objective.py
python -B -m pytest -q -p no:cacheprovider
python3 -B tools/check_docs.py --self-test
```

These results support the correctness checks needed for the [5.6 mechanics pilot](05-6-Pilots-and-M6-Handoff.md). The missed pairing remains open for learning and comparison work. CERT ranking quality and the effect of R on it remain empirical questions.

## Version 1 record

The implementation, dates, results and acceptance below apply to the first version.

**Version 1 update:** 9 November 2026. **Historical status:** Integrated synthetic checks and probes verified locally. Accepted by the project owner on 9 November 2026. **Contributor:** Codex.

[Issue #35](https://github.com/Hsenabbass/ADTG/issues/35) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

## Goal and evidence

Check that the 5.2–5.4 code follows the approved history, loss and replay rules, then test which changes the detector can see and learn on controlled inputs. Keep implementation checks, synthetic capability and later CERT evidence separate. [Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved) · [M3 protocol](../milestones/03-Study-Design.md)

| Gate E claim | Conditions and local evidence |
|---|---|
| E-C1. Strict prefix and replay | Starting from an empty cursor, one commit advances by exactly one genuine timestamp group. Strict cutoffs then expose only earlier groups, so the property holds by induction when callers commit the observed groups. The independent prefix oracle, a 257-target timestamp group, and frozen scoring with perturbed same-time and future rows passed. |
| E-C2. Explicit view and context isolation | At fixed retrieval and availability, changing fields excluded by a mask leaves the visible input equal. The checks changed the clock and action with the corresponding view disabled. A complete other-slot swap preserved the event and own slot, and the logit had gradients through both populated relation roots. |
| E-C3. Sampling and common eligibility | A bounded search inspects distinct candidates in the seeded order. For a uniform order, swapping any two eligible candidates leaves the law unchanged, so their probabilities of being the first eligible candidate are equal conditional on success. The scan oracle checks support and finite caps. The integrated controls check common auxiliary plans, preserved event contrasts and failure of an unavailable shuffle path. |
| E-C4. Numerical loss and updates | Within a block, weights and eligibility are fixed during gradient accumulation. Dividing each task sum by its own eligible count gives the gradient of its mean by linearity. The direct loss and gradient calculations, empty attention masks, chunk agreement, and optimizer boundary tests passed. |
| E-C5. Taxonomy and interpretation | The four flag predicates use fixed reference counts and strict history. All 16 defined patterns have synthetic witnesses. Conditional contrasts identify the intended pairing on the fixture, and the tests distinguish undefined evidence and coupled changes. CERT occurrence and detection performance remain empirical questions. |

The table traces the integrated checks to the existing implementation records and test oracles. [5.2 history and sampler](05-2-Histories-and-Contrast-Sampling.md) · [5.3 training and checkpoint checks](05-3-Reference-Training-and-Checkpoints.md) · [5.4 control and gradient checks](05-4-Cross-Relation-Objective-and-Controls.md) · [5.5 fixtures](../../tests/test_dependency_probes.py)

The frozen adapter now accepts an explicitly supplied final-test frame with its genuine validation prefix. The test first attempts scoring before replaying validation, then checks the resulting scores against direct model evaluation after the prefix is present. Parameters remain frozen, labels enter through the evaluator, and the evaluator reports the model's float32 precision. The development runner still evaluates validation. All final-test frames used here were fabricated. [Frozen adapter](../../src/models/reference_training.py) · [Evaluator](../../src/eval/runner.py)

## Taxonomy probes

The probe function evaluates the E5 rules with a direct scan. It first selects observations strictly before the target. S checks whether the pair is unseen given that both endpoints have appeared in the relation. T checks the hour-of-week frequency. C checks the action given relation, role and department. R checks the action given those same fields and the latest earlier other-relation action and lag bin. It compares R against the C marginal restricted to events with defined other context. Unknown flags remain explicit for insufficient support, unknown attributes, missing history and conflicting latest actions. [E5 definitions](05-1-Design-and-Development-Contract.md#e5-how-we-check-what-a-test-case-changes) · [Probe code](../../src/eval/dependency_probes.py)

Each cell below is a tested synthetic witness. The fixture varies pair support, clock bin, action and the earlier action order against fixed reference tables. Its conditional action counts sum to the stated marginal counts. These witnesses establish realizability under the declared fixture rules. Natural CERT support remains unmeasured for all cells.

| S/T flags | Neither C nor R | C | R | C and R |
|---|---|---|---|---|
| Neither S nor T | ∅ | C | R | CR |
| S | S | SC | SR | SCR |
| T | T | TC | TR | TCR |
| S and T | ST | STC | STR | STCR |

The S-only cell witnesses that an unseen pair can carry a familiar action under these definitions. In a separate edit with C already active, reversing the two other-relation actions preserved the target, times and action counts and changed only R. Moving that target one hour later with the history fixed changed both T and R because it also changed the lag bin. This is a coupled edit. [Taxonomy and preservation fixtures](../../tests/test_dependency_probes.py)

## Dependency and shortcut results

The learning fixture crosses Connect and Disconnect with the two possible orders of Logon and Logoff. The two labels have the same multisets of current-plus-own inputs and of other-relation inputs. Each pair preserves scope counts, record times, retained lengths and attributes. A scorer using either marginal alone assigns the same two scores, as a multiset, to both labels on this fixture. The shared scorer can use their combination.

With fixed seed 42 and 96 updates on the two matched pairs, mean binary pair loss went from **1.398999 to 0.000013**. The two genuine-minus-replacement logit margins moved from **−0.0347 and 0.0228** to **27.65 and 23.37**. Rebuilding the same patterns with renamed endpoints preserved all model-visible inputs. This is a controlled learning and identity check on the same four patterns. [Balanced learning fixture](../../tests/test_dependency_probes.py)

A separate donor fixture showed why matching bins alone leaves shortcuts. The accepted replacement shared availability and volume bins with the original, while it had **2 retained records instead of 1**, a **7-second** latest-record age instead of **10 seconds**, and **2 missing department values instead of 0**. The same target had a populated other slot and lacked common auxiliary eligibility. The post-commit audit also found a generated action contrast that matched another genuine row at the same timestamp. These are measured fixture differences. The full training and frozen inference interventions retain their coverage and score-difference outputs for the later runs. [Shortcut fixture](../../tests/test_dependency_probes.py) · [5.4 diagnostics](05-4-Cross-Relation-Objective-and-Controls.md#frozen-inference-diagnostic)

On the four-fit fixture, a common validation replacement changed the anomaly score for one target by **+0.02134** for the reference, **+0.02890** for the proposed model, **+0.02060** for the same-relation control and **−0.00675** for shuffled training. The original input and observed cursor were held fixed. These are score sensitivities on one synthetic target. [Four-fit replacement check](../../tests/test_reference_controls.py)

## Reproduction and handoff

Use the pinned reference environment. The focused command prints the learning result. The full command includes the four training variants, frozen replay, failure artifacts and the Apple MPS checks on a host with MPS access.

```sh
python -B -m pytest -q -s -p no:cacheprovider tests/test_dependency_probes.py tests/test_reference_controls.py::test_all_variants_match_event_plans_steps_capacity_and_initial_weights
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m pytest -q -p no:cacheprovider
python3 tools/check_docs.py --self-test
```

The focused run passed **25 cases** and the full regression suite passed **173**, including the Apple MPS checks. Documentation and local link checks passed. Representative resource and donor-coverage measurements belong to the [5.6 preflight](05-6-Pilots-and-M6-Handoff.md). Gate E's joint-encoder comparators remain an open inventory item for the corresponding comparisons. The integrated findings cover the four implemented fits and support the handoff to 5.6.

The prior design review remains in the [historical issue record](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-5-Correctness-and-Dependency-Probes.md).

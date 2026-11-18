# 5.5 — Correctness, shortcuts and taxonomy probes

**Updated:** 9 November 2026. **Status:** Integrated synthetic checks and probes verified locally. Accepted by the project owner on 9 November 2026. **Contributor:** Codex.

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

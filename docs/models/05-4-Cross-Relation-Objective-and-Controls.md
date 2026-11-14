# 5.4 — Cross-relation objective and matched controls

**Updated:** 9 November 2026. **Status:** Implemented and locally verified on synthetic fixtures. Accepted by the project owner. **Contributor:** Codex.

[Issue #34](https://github.com/Hsenabbass/ADTG/issues/34) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

## Goal and implementation

Test whether explicitly learning the alignment between two event streams helps. All four fits use the same [5.3 encoder and training schedule](05-3-Reference-Training-and-Checkpoints.md), [5.2 sampling](05-2-Histories-and-Contrast-Sampling.md) and scalar scoring head. The extra task rewards higher compatibility for one input than for a matched history replacement. [M3 comparison rules](../protocol/03-2-Evaluation-and-Comparisons.md) · [Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved)

| Fit | Event training inputs | Extra task |
|---|---|---|
| Reference | Genuine event and its accepted event contrasts | Weight 0 |
| Proposed | Same as reference | Genuine versus replacement A in the other-relation slot |
| Same-relation control | Same as reference | Genuine versus a replacement in the own-relation slot |
| Shuffled training | Replace other history on the positive and on every accepted event contrast | Other-relation donor A versus donor B |

The three extra tasks start at weight 0.5 and share one eligibility rule. A target needs an accepted event contrast, two distinct valid other donors and one valid own donor. For example, if A exists but B does not, the proposed and same-relation fits still train on the event contrasts. All ordinary validation uses genuine observed histories.

## Matched training

[Input routing](../../src/models/reference_controls.py) selects complete history slots. An endpoint or time alteration gets a donor at its rebuilt pair and cutoff. The action alteration reuses the positive donor because its pair and cutoff are unchanged. An empty other slot stays empty. The full shuffled fit stops if any required nonempty path is unavailable or if the shuffled inputs change the event contrast identities. The audit records the failed path and how many training targets were committed.

```text
for each complete timestamp group in a training block:
    build the common event contrasts from genuine earlier history
    resolve and record required donor plans
    score the event inputs and each eligible auxiliary negative
    accumulate gradients for the two tasks separately
    commit the original group
divide each gradient sum by its own eligible target count
add the weighted auxiliary gradient, clip once, and take one optimizer step
```

The auxiliary penalty adds softplus of the negative positive logit and softplus of the replacement logit. The positive term is repeated in the objective, using the same logit as the corresponding event positive. For example, if a block has two event-eligible targets and one common auxiliary target, divide the event gradient by two and the auxiliary gradient by one before applying weight 0.5. A task with zero eligible targets contributes zero. This follows from differentiating the two block means at fixed weights. Under the genuine event paths, a zero auxiliary weight reproduces the reference update. The shuffled fit still changes event inputs if its auxiliary weight is zero.

The [shared trainer](../../src/models/reference_training.py) uses separate gradient sums and preserves the original cursor. The epoch audit records support, rejection reasons, prefix and retained volumes, latest-record age, and role and department differences on retained first-hop records. It also records positive-minus-negative logit margins as a contrast difficulty diagnostic. Matching counts and availability still leaves differences in the content and difficulty of the examples.

For a paired run, give each variant the same saved epoch-zero checkpoint using `--initial-checkpoint`. The runner validates preparation, model, sampler and schedule settings. The plan records the source checkpoint digest, and the training audit includes digests for the accepted event plans, common auxiliary plans, shuffled paths and optimizer boundaries. Compare these with the recorded seeds and preparation identity. A completed shuffle audit covers every training path used by that fit.

## Frozen inference diagnostic

The [development runner](../../src/eval/reference_runs.py) accepts `--variant reference`, `proposed`, `same_relation` or `shuffled`. The reference and proposed fits also accept the approved separated view masks through `--views`. The two joint-encoder comparisons remain separate work in the Gate E inventory.

With `--variant proposed --inference-disruption`, the runner first selects the checkpoint using ordinary validation. It then restores that checkpoint for a second score-only pass. A distinct seeded validation donor stream supplies replacements. Targets with unavailable replacements keep their genuine inputs, and every update commits the genuine event. The original predictions and selection ledger remain available. The diagnostic writes separate predictions, paired score changes and donor outcomes. It reports coverage and score changes over all targets and the matched subset, with pooled AP and AUROC changes over the whole validation split when defined. This measures score sensitivity to the intervention.

## Evidence and handoff

The [5.4 tests](../../tests/test_reference_controls.py) exercise all four fits with one saved initialization and check matching capacity, contrast plans, common auxiliary eligibility and optimizer steps. A direct binary loss calculation checks the combined gradient when the two tasks have different eligible counts. Other fixtures verify the zero-weight reduction, endpoint and time substitutions, failure without a fallback, genuine frozen evaluation, and repeatable diagnostic scores and artifacts.

The full suite passed **149 tests**, including **8 for 5.4**. The Apple MPS auxiliary step ran with CPU fallback disabled. Its event and auxiliary losses agreed with CPU within absolute tolerance 0.0001 on the fixture. Documentation and local link checks passed.

Run the suite with the [reference requirements](../../requirements-reference.txt).

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m pytest -q -p no:cacheprovider
python3 -B tools/check_docs.py --self-test
```

Gate F still owns representative runtime and real-data donor coverage. [5.5](05-5-Correctness-and-Dependency-Probes.md) uses the implemented controls, matching evidence and diagnostic artifacts for integrated checks. 5.6 owns the readiness runs under the later approved budget.

The prior November 7 settings are preserved in the [historical issue record](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-4-Cross-Relation-Objective-and-Controls.md).

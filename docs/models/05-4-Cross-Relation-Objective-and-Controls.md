# 5.4 — Cross-relation objective and coverage

[Issue #34](https://github.com/Hsenabbass/ADTG/issues/34) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 25 November 2026. **Status:** Version 2 locally verified and accepted by the project owner on 25 November 2026. Issue #34 is closed. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Check that the proposed model gets an extra training signal from an isolated other-history swap, and record where that signal is available. Read the device example, then the loss, coverage report and checks. The matched reference and control fits remain in the comparison plan. [Version 2 contract](05-1-Design-and-Development-Contract.md)

## What R changes

For a device connection, keep the current event and earlier device history. Replace the session block with one built from a different user-computer pair first seen in warmup or training strictly before the event. For a session event, the roles of the two blocks reverse. The replacement keeps the same three groups of history, matching their occupancy and approximate prefix counts. For example, histories of three and four prior pair events are both in the 3–6 count bin and are eligible to match. Equal visible inputs are rejected. The sampler uses the event's cutoff and only advances replay over original observations.

The actual scorer field layout has one current-event segment and one segment per named relation. The tests compare the current-event and own-relation segments before and after the swap exactly. They also verify the next timestamp group still reads genuine history. In a test where the replacement had four prior records and the original had three, the latest record was four seconds old in the replacement and six seconds old in the original. This illustrates differences the matching rule allows. [Sampler](../../src/models/one_hop.py) · [Scorer tests](../../tests/test_one_hop_cross_objective.py)

## How R changes training

The ordinary exercise uses targets with an accepted event alteration. R uses the subset with an accepted replacement. Both use the same genuine score. The R penalty rewards higher genuine compatibility and lower swapped compatibility. In logit form, it is softplus of the negative genuine logit plus softplus of the swapped logit, the same paired binary penalty used in [5.3](05-3-Reference-Training-and-Checkpoints.md#how-learning-works).

For example, a block with two accepted event alterations and one accepted R swap divides the event-loss sum by two and the R-loss sum by one. Multiply the R average by the configured R weight, which defaults to 0.5, then add it to the event average. A failed search still lets that target contribute its ordinary event loss. A block with no successful R swap has zero R loss.

```text
for each original training target at the current timestamp:
    build the genuine input and try one authorized event alteration
    if the event alteration succeeds and the other history is populated:
        search for an earlier replacement at the target cutoff
    record the R outcome
    if the replacement is valid, stage it and audit the two other-history blocks
commit each timestamp group using its original observations
with fixed weights inside the optimizer block:
    use all eligible event pairs for the event mean
    use only accepted R pairs for the weighted R mean
    audit genuine-minus-swap logits before the weight update
    apply the combined gradient once after clipping
```

## What the report measures

The training runner writes a `cross_audit` for each completed epoch in `fit.json`. Breakdowns use the target's relation and the chosen S/T/C exercise. The audit counts empty other histories, absent candidate support, search exhaustion and cap hits separately. It reports the acceptance fraction among all targets, among targets with a valid event alteration, and among targets with both a valid event alteration and a populated other history. The last denominator includes targets with zero alternate candidates. Empty denominators are null.

For accepted swaps, the report compares original and replacement totals and retained counts for each group, and the time since the latest edge for populated groups. It records separate means, mean absolute differences, and how often the replacement value is higher or lower. For scored training pairs, it also records the mean genuine logit minus swapped logit and the count where the genuine logit is strictly higher. Those margins describe training pairs as the weights change during the epoch. A replay-only coverage check reports the sampling counts and group differences with no scored-pair margins. [Audit implementation](../../src/models/one_hop_audit.py) · [Trainer integration](../../src/models/one_hop_training.py)

## Correctness and limits

| Claim | Reasoning and verification |
|---|---|
| 5.4-V2-C1. Only the other-relation segment can change at the scorer, given a canonical prefix and a valid donor plan. | The scorer projects each history group independently before joining relation blocks. The replacement reuses the current event and own block and has no write path to observed state. The test checks both replacement directions and the next genuine scores' input history. Distinct blocks before projection can have equal learned summaries. |
| 5.4-V2-C2. R contributes on its own eligible subset. | An accepted R target has an accepted event alteration by construction. At fixed block weights, differentiation is linear in the two means. With no swaps, the R term and gradient are zero. The 5.3 numerical test compares the combined gradient with separately constructed binary losses. The 5.4 fixture exercises absent support with ordinary training still active and a target with neither training term. |
| 5.4-V2-C3. The report describes the observed sample and search policy. | Each target gives one R outcome. Remove event-ineligible targets and then empty other histories to get the three nested denominators. Accepted replacements are a subset of each. The fixture checks the exact counts and gaps and the production path attaches observed margins only to accepted pairs. |

Matching controls occupancy and broad prefix volume. Retained length, precise volume, recency and actions can still differ. A positive training margin measures the model's response to this exercise. Testing whether the model learns the pairing when individual histories have the same distributions belongs to [5.5](05-5-Correctness-and-Dependency-Probes.md). Representative CERT coverage belongs to [5.6](05-6-Pilots-and-M6-Handoff.md), and M6 owns detection comparisons.

## Local evidence

The focused 5.2–5.4 suite had 24 passes. The full suite had 212 passes and two skips for Apple GPU access. A replay-only check reused the first 256 pilot training targets from [5.2](05-2-Histories-and-Contrast-Sampling.md#version-2-verification-and-handoff), with seed 42 and epoch 0. It read warmup and training observations only. All targets had a valid ordinary alteration.

| Target relation | Targets | Empty other history | Reached search cap | Accepted R swaps |
|---|---:|---:|---:|---:|
| Session | 157 | 60 | 78 | 19 |
| Device | 99 | 0 | 57 | 42 |

Among accepted swaps with a populated exact-pair group, the average absolute gap between the two latest-record ages was about 30.3 hours for session targets and 28.0 hours for device targets. Those are properties of sampled replacements in one early window. The check used no model fit, scores or incident annotations.

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop.py tests/test_one_hop_training.py tests/test_one_hop_cross_objective.py
python3 -B tools/check_docs.py --self-test
```

## Version 1 record

The implementation, dates, results and acceptance below apply to the first version.

**Version 1 update:** 9 November 2026. **Historical status:** Implemented and locally verified on synthetic fixtures. Accepted by the project owner. **Contributor:** Codex.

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

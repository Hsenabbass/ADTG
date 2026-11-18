# 5.3 — Reference model, training and checkpoints

**Updated:** 9 November 2026. **Status:** Implemented and locally verified on synthetic fixtures. Accepted by the project owner. **Contributor:** Codex.

[Issue #33](https://github.com/Hsenabbass/ADTG/issues/33) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

## Goal and implementation

Train the event-only reference under [Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The reference receives both histories and uses the shared compatibility head, with auxiliary weight zero. Its anomaly score is the sigmoid of the negative logit. Higher scores indicate lower learned compatibility. The score concerns the contrast task defined in [M3](../milestones/03-Study-Design.md#5-how-training-works).

| Component | Behavior |
|---|---|
| [Encoder](../../src/models/reference.py) | Converts the [5.2 feature trees](05-2-Histories-and-Contrast-Sampling.md) to float32 tensors. Two temporal attention layers process each active structure, time and context view. Each view shares weights across relation and scope tags. Cross-attention and one head combine the current event with both histories. The approved 64-wide encoder has four heads and a 1,430-input scoring layer. Empty or disabled slots are hard-zeroed with an availability mask. |
| [Trainer and replay adapter](../../src/models/reference_training.py) | Resets and replays genuine warmup each epoch, then uses 5.2 event contrasts for the event loss. The optimizer holds weights fixed across whole-group blocks. A frozen adapter checks each incoming timestamp group against the restored observed stream. |
| [Development runner](../../src/eval/reference_runs.py) | Uses the M4 development loader, replay guards, prediction format and evaluator. It saves the initial weights and each declared checkpoint, then reloads a separate frozen instance for validation. It records the schedule, checkpoint and preparation identities, code digests, per-epoch and validation timings, sampled memory, and every launched validation. |

The sampler and encoder use the same active views. Model inputs use the frozen training category codes and 5.2 transforms directly. Padding and absent histories contribute no attention message. A real historical record can use its residual when it has no children.

## Training and validation checks

```text
for each declared epoch:
    reset the observed cursor and replay warmup
    for each block of consecutive complete timestamp groups:
        keep weights fixed and clear the gradient sum
        for each group:
            score genuine and eligible altered inputs in bounded chunks
            add each eligible target's event-loss gradient
            commit the original group
        if the block has eligible targets:
            divide the gradient sum by that count
            clip once and take one AdamW step
    at a declared candidate epoch, save and send a weight snapshot to the evaluator
```

For an eligible target, the positive penalty is softplus of the negative genuine logit. Each altered logit contributes its softplus divided by the target's contrast count. This follows from substituting the sigmoid into the binary log loss. The derivatives are sigmoid minus one for the genuine logit, and sigmoid divided by the contrast count for each altered logit. For example, genuine compatibility 0.8 and altered compatibility 0.2 give a loss of about 0.446. At fixed weights, differentiation is linear, so dividing the accumulated gradient by the eligible target count gives the same block mean gradient as a single computation in exact arithmetic. The tests check this with mixed eligibility and allow small float32 differences.

Weights remain fixed during each block while the 5.2 cursor advances one genuine group at a time. Thus a later group sees earlier observations in the same block, and a simultaneous event cannot change another target's inputs. A block with no eligible targets advances replay and skips the optimizer step. Initialization and contrast sampling use separate random streams. AdamW follows the approved settings and decays matrices, including the learned slot-tag matrix.

The runner freezes a restored checkpoint, verifies its preparation and training vocabulary, and replays warmup and training before scoring validation. It preserves completed groups and reports unscored targets when a failure interrupts validation. The evaluator alone receives annotations. Full validation selects the highest pooled AP among completed candidates with both classes, breaking exact ties toward the earlier epoch. The fixed pilot keeps the last scheduled checkpoint for mechanics. The checkpoint contains weights and provenance, so failed fits restart cleanly with a new run directory.

## Running and evidence

Use isolated CPython 3.14.5 with [the reference requirements](../../requirements-reference.txt). The local tests used PyTorch 2.9.1, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1 and scikit-learn 1.9.1. The classical command and environment stay separate. `python -B -m src.eval.reference_runs --help` lists the options. A development run requires the prepared root, a new output directory, dataset, declared epochs and candidate epochs, and wall-time, memory and disk limits. Memory samples record the process tree when the host permits it, alongside process RSS and MPS driver allocation where available. Resource limits are checked at processing boundaries, with total output size checked at artifact boundaries. A single blocked operation can delay a cooperative limit check.

The [synthetic tests](../../tests/test_reference.py) check hand-calculated attention, empty masks, event loss and gradients, eligible-target averaging, whole-group updates, chunk agreement, learning on a controlled action fixture, frozen replay, and incomplete-run records. A fixture prepared by the M4 pipeline exercises prediction and evaluation artifacts, and a separate process reproduces validation scores to absolute tolerance 0.0000001. CPU and Apple MPS checks exercise logits, gradients, a training step and checkpoint scoring with fallback disabled.

The full suite passed **141 tests**, including **11 for 5.3**, with the Apple MPS check enabled. Documentation and local link checks passed.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m pytest -q -p no:cacheprovider
python3 -B tools/check_docs.py --self-test
```

The fixtures establish local correctness evidence for the reference. Gate F still owns representative resource measurements and donor coverage. [5.4](05-4-Cross-Relation-Objective-and-Controls.md) uses the shared encoder, training schedule, event-loss path and checkpoint evaluator.

The prior November 7 settings are preserved in the [historical issue record](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-3-Reference-Training-and-Checkpoints.md).

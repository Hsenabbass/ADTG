# 5.3 — Proposed model, training and checkpoints

[Issue #33](https://github.com/Hsenabbass/ADTG/issues/33) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 25 November 2026. **Status:** Version 2 implemented and locally verified. The project owner accepted 5.3 on 25 November 2026, and issue #33 is closed. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Fit, save and restore the one proposed model from the [5.1 contract](05-1-Design-and-Development-Contract.md). Start with how the model reads an event, then follow training, frozen scoring and the checks. Comparison fits remain later work.

## What the model reads

The model sees the current event and the two earlier histories built in [5.2](05-2-Histories-and-Contrast-Sampling.md). For each past edge, the same small network reads its group, age and action. It maps the edge's eight fields through two layers of width 16 with a ReLU between them. A ReLU keeps positive values and clips negative ones to zero. The model averages the resulting vectors separately inside each history group. For example, two edges with first coordinates 2 and 4 produce a group mean with first coordinate 3. An empty group gives a zero vector and a separate occupancy field. Counts and elapsed times follow the group means in the layout defined in 5.1.

The session and device blocks stay separate until the scorer joins them with the current-event vector. Each block has 63 fields at the default width. The current-event vector has 10 fixed fields plus the two expanded category vocabularies, each including missing and unknown entries. The joined vector passes through a 32-unit layer with ReLU and a final linear layer to yield one real number, the compatibility logit. The head sees both histories together, so its response to a session pattern can depend on the device pattern. [Scorer and model settings](../../src/models/one_hop_training.py)

## How learning works

For each genuine training event, 5.2 tries one change to the computer, time or action. If it can also find an eligible R swap, it offers a second altered example with only the other history changed. The small network uses the same scorer for all inputs. Training pushes the genuine logit up and both kinds of altered logits down. Each task averages over the events for which it had a usable altered example. Multiply the R average by the configured weight, initially 0.5, and add it to the ordinary task average. The scorer gets the same genuine logit in both exercises. Incident annotations play no role in fitting.

For a genuine logit g and an altered logit h, binary log loss equals softplus of −g plus softplus of h. Substituting the sigmoid into the two log penalties yields this expression. Its derivatives are sigmoid of g minus one and sigmoid of h. For genuine compatibility 0.8 and altered compatibility 0.2, the penalty is about 0.446. A block containing ten event examples and two eligible R examples divides the event sum by ten and the R sum by two. With no eligible swaps the R term is zero. A block with no eligible event examples advances history and skips the weight update.

```text
fit verified warmup and training observations
    fit the category vocabulary on training and initialize the scorer
    for each declared epoch:
        reset to the genuine prefix at the start of the complete-group target window
        stage inputs for each complete timestamp group, then commit its observations
        at the first group ending at or above the block target, or at the end:
            count eligible event and R examples separately
            if the block has eligible event examples:
                accumulate chunk gradients using the two full-block counts
                check and clip the gradient norm, then take one AdamW step
        save an independent snapshot of that epoch's weights

score using a separate restored model
    verify the preparation, vocabulary and next complete observed batches
    rebuild the permitted prefix by replaying original observations
    compute all scores for each timestamp group, then commit its observations
    on failure, roll back the current batch and record its targets as unscored
```

The default block target is 256 observed events, and a chunk holds up to 64 eligible events' inputs and gradients. Before the last group enters, the block has fewer than 256 events, so the maximum staging count is 255 plus the largest timestamp group's size. Each staged target has up to three inputs, with bounded edge rows per input. A complete-group window may restrict fitting by training-row offsets. Events before it still supply history. Because replay state is the position in an index of genuine events, each epoch can reset and advance directly to the verified starting boundary. The original prepared training partition supplies category vocabularies. CPU float32, the AdamW settings and the defaults in 5.1 are explicit in the training configuration. PyTorch initialization uses a separate seed derived by reducing the 128-bit initialization-domain digest modulo two to the power of 64. The sampler uses the 5.2 keyed streams with epoch 1 for the first training pass.

## How scoring and checkpoints work

At scoring time, the model receives only the genuine event and its earlier histories. Convert the logit to compatibility with a sigmoid and subtract from one. Compatibility 0.85 gives anomaly score 0.15. The code evaluates the sigmoid of the negative logit, which gives the same result by algebra and avoids subtracting a rounded value close to one. A large score means the event fits the learned patterns poorly. Estimating a probability of a real incident would require separate calibration evidence.

The fit runner saves the starting weights and one snapshot per completed epoch. Each contains the configuration, ordered relations, training vocabularies, preparation and preprocessing identities, seed and source digests. The run record gives each saved file's SHA-256 and records index, sampling and optimization times, coverage, and sampled memory. The frozen scorer loads weights on CPU and rebuilds the prefix from the same prepared observations. Validation uses warmup and training as its initial prefix. The detector can also replay validation before a separately authorized held-out run. The 5.3 command scores validation observations only. The separate M4 evaluator can join annotations to the resulting prediction table. A failed scoring run preserves earlier successful batches and writes error rows for the remaining known targets.

The [local runner](../../src/eval/one_hop_runs.py) supports `fit` and `score` subcommands. Use the [neural requirements](../../requirements-reference.txt). Each command requires a prepared root, a new output directory and a dataset name (`pilot` or `full`). Scoring also takes a saved checkpoint. For fits, `--settings` accepts JSON with `training`, `history` and `sampling` overrides. For example, `{"training":{"block_targets":128},"history":{"latest":4}}` overrides those two defaults. Resource checks use the 5.1 local limits at processing and artifact boundaries. The checkpoint saves weights for scoring, and a failed fit restarts in a new directory.

5.6 added `--device mps` for native Apple GPU execution with CPU fallback disabled. CPU remains the default. Both devices save CPU snapshots, and a scorer can restore on either backend. The checkpoint records the original training device. [Device checks](05-6-Pilots-and-M6-Handoff.md#version-2-pilot-method)

## Correctness and evidence

| Claim | Reasoning and verification |
|---|---|
| 5.3-V2-C1. Separate task means give the intended block gradient, conditional on fixed parameters for that block. | Split each task's sum across chunks while using the same full-block denominator in each chunk. Linearity gives the block gradient in exact arithmetic. Clip and update only after accumulating it. [Tests](../../tests/test_one_hop_training.py) compare the objective and gradients with independently assembled binary losses and compare updated weights at different chunk sizes. |
| 5.3-V2-C2. Frozen scores use strictly earlier observed history, conditional on complete canonical inputs and the verified 5.2 prefix lookup. | At each group, 5.2 reads strictly before its cutoff. After the group's scores are computed, committing only its observations makes the next strictly earlier prefix available. A failed batch restores the original cursor before propagating the error. Tests check incomplete groups, failed-batch replay and the earlier splits needed for validation and test. |
| 5.3-V2-C3. Weights and the genuine prefix suffice to reconstruct a score under the same CPU configuration. | The scorer has no learned replay state. It recomputes its summary from the supplied prefix and fixed weights. A separate process reproduces fixture scores within an absolute tolerance of 0.0000001. Numerical parity across different runtimes or hardware requires its own check. |

The [5.3 tests](../../tests/test_one_hop_training.py) also check the group mean by hand, both history blocks reaching the head, rejection of an interrupted epoch snapshot, and a manifest-backed run with synthetic data. The existing evaluator accepted the complete prediction file and rejected the failed file. In a controlled action-only fixture, the mean training penalty fell from 1.395 to 0.595 over 24 fixture epochs. The 5.3 local suite had 208 passes and two skips for Apple GPU access. [5.4](05-4-Cross-Relation-Objective-and-Controls.md) verifies the R exercise and its coverage report. The real-data training pilot remains in 5.6.

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop_training.py tests/test_one_hop.py
python3 -B tools/check_docs.py --self-test
```

## Version 1 record

The implementation, dates, results and acceptance below apply to the first version.

**Version 1 update:** 9 November 2026. **Historical status:** Implemented and locally verified on synthetic fixtures. Accepted by the project owner. **Contributor:** Codex.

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

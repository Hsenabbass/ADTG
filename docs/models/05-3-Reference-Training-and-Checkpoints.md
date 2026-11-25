# 5.3 — Proposed model, training and checkpoints

[Issue #33](https://github.com/Hsenabbass/ADTG/issues/33) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 26 November 2026. **Status:** Implemented and locally verified. The project owner accepted 5.3 and closed #33 on 25 November 2026. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Train the [proposed model](05-1-Design-and-Development-Contract.md) on complete timestamp groups and reproduce its scores from a saved checkpoint. The scorer maps prepared inputs to a logit, the trainer updates its weights, and the frozen runner reconstructs the permitted history for evaluation.

## What the model reads

The [5.2 builder](05-2-Histories-and-Contrast-Sampling.md) supplies the current event and ordered session and device blocks. The scorer packs the retained rows and applies the same affine–ReLU–affine network to their eight fields. ReLU retains positive values and clips negative values to zero. The scorer sums the resulting vectors by group and divides by the group size, using a divisor of one for an empty group. For example, first coordinates of 2 and 4 average to 3. An empty group gives a zero vector with a separate false occupancy bit.

At the starting widths, each relation block has 63 fields after adding the group scalars and elapsed values. The current vector has 10 fixed fields plus the two category vocabulary sizes, including missing and unknown entries. Concatenate the current and ordered relation blocks, then apply an affine layer of width 32, ReLU, and a scalar affine output. This single scoring head can make the contribution of one relation depend on the other. [Scorer implementation](../../src/models/one_hop_training.py)

## How learning works

The same scorer processes genuine inputs, accepted event alterations, and accepted cross-relation swaps. Let $g$ be a genuine logit, $h$ an altered logit and $`\sigma`$ the sigmoid. Give the genuine input task label one and the altered input task label zero. Their two binary log-loss terms are

```math
\ell(g,h)=-\log \sigma(g)-\log(1-\sigma(h))
=\log(1+\exp(-g))+\log(1+\exp h).
```

The derivatives with respect to $g$ and $h$ are $`\sigma(g)-1`$ and $`\sigma(h)`$, respectively. With genuine compatibility 0.8 and altered compatibility 0.2, the loss is about 0.446. The implementation uses stable softplus operations on the logits.

Compute one mean for event pairs and one for R pairs, then add the latter with default weight 0.5. For example, a block with ten event pairs and two R pairs uses denominators ten and two. With an empty R set, the R contribution is zero. With an empty event set, advance the observed history and skip the update. Incident annotations stay outside the fit. [Objective definition](05-1-Design-and-Development-Contract.md#formal-contract-and-verification)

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

The default block closes at the first complete group at or beyond 256 targets, or at the window end. At most 255 plus the largest timestamp group's size can be staged, with up to three inputs per eligible target. A gradient chunk uses up to 64 eligible targets. Earlier observations outside the fit window still supply history, and the complete training partition supplies category vocabularies. Replay can seek to the verified starting group at each epoch because its state is a position in the observed index. PyTorch initializes on CPU in float32 with the 128-bit initialization-domain digest reduced modulo $`2^{64}`$. The training sampler starts at epoch 1. The AdamW settings are listed in [5.1](05-1-Design-and-Development-Contract.md#pilot-defaults-and-tunable-settings).

## How scoring and checkpoints work

At scoring time, the model receives only the genuine event and its earlier histories. Convert the logit to compatibility with a sigmoid and subtract from one. Compatibility 0.85 gives anomaly score 0.15. The code evaluates the sigmoid of the negative logit, which gives the same result by algebra and avoids subtracting a rounded value close to one. A large score means the event fits the learned patterns poorly. Estimating a probability of a real incident would require separate calibration evidence.

The fit runner saves the starting weights and one snapshot per completed epoch. Each contains the configuration, ordered relations, training vocabularies, preparation and preprocessing identities, seed, and source digests. The run record adds each file's SHA-256, phase timings, coverage, and sampled memory. A frozen scorer restores the snapshot and rebuilds the observed prefix from the same preparation. Validation begins with warmup and training. The detector also supports a separately authorized held-out path that requires genuine validation replay first. The CLI's score command is for validation. The evaluator joins labels after scoring. On failure, the runner preserves previously completed batches and reports known failed or unscored targets.

The [local runner](../../src/eval/one_hop_runs.py) supports `fit` and `score` subcommands. Use the [neural requirements](../../requirements-reference.txt). Each command requires a prepared root, a new output directory and a dataset name (`pilot` or `full`). Scoring also takes a saved checkpoint. For fits, `--settings` accepts JSON with `training`, `history` and `sampling` overrides. For example, `{"training":{"block_targets":128},"history":{"latest":4}}` overrides those two defaults. Resource checks use the 5.1 local limits at processing and artifact boundaries. The checkpoint saves weights for scoring, and a failed fit restarts in a new directory.

CPU is the default. Use `--device mps` for native Apple GPU execution with CPU fallback disabled. Both backends save CPU snapshots and can restore them. The checkpoint records the training device. [Device checks](05-6-Pilots-and-M6-Handoff.md#pilot-method)

## Correctness and evidence

| Claim | Reasoning and verification |
|---|---|
| **5.3-C1 · Block gradient** | At fixed weights, using each task's full-block denominator in every chunk gives the same total gradient as the unsplit block in exact arithmetic. Clip only after accumulation. [Tests](../../tests/test_one_hop_training.py) compare direct binary losses, gradients and updated weights at different chunk sizes. |
| **5.3-C2 · Replay** | With complete canonical groups and strict lookups, scoring before each genuine commit preserves the earlier-prefix invariant. A failed batch restores the prior cursor. The tests cover incomplete groups, batch rollback and the split prefixes for validation and synthetic held-out input. |
| **5.3-C3 · Checkpoint sufficiency** | With the same weights, preprocessing and genuine prefix, the scorer recomputes its inputs. A fresh process reproduced fixture scores within absolute tolerance of 0.0000001. Cross-device agreement is measured separately in 5.6. |

Additional checks cover the group mean by hand, both relation blocks reaching the scorer, interrupted snapshots, and a manifest-backed synthetic run whose complete prediction file passed the evaluator and whose failed file was rejected. On an action-only fixture, mean training loss fell from 1.395 to 0.595 in 24 fixture epochs. The 5.3 suite recorded 208 passes and two GPU-access skips. [Cross-relation tests](05-4-Cross-Relation-Objective-and-Controls.md) · [CERT pilot](05-6-Pilots-and-M6-Handoff.md)

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop_training.py tests/test_one_hop.py
python3 -B tools/check_docs.py --self-test
```

# M3.1 paired R benchmark models

The benchmark uses Poštuvan’s TGN, GraphMixer and DyGFormer from the pinned CTDG anomaly-detection release. GraphMixer and DyGFormer reuse the M1 model and swap adapters. TGN uses the upstream memory model with one attention layer, two heads and ten recent neighbors. Its new adapter applies the same matched swap to the joint source and destination history query. The M1 ADTG TGN is a separate implementation. [Pinned upstream source](https://github.com/timpostuvan/CTDG-link-anomaly-detection/tree/de599d13401da64a55357332956b479d853e83d0) · [Local dependency setup](../docs/milestones/01-Competitor-Reproduction.md#development-benchmark-setup)

The TGN adapter updates memory only for the endpoints and sampled neighbors read by the current one-layer forward pass. A fixed-weight check on an ATLAS training prefix reproduced the upstream implementation’s 12,088 genuine and swapped logits with a maximum absolute error of about `1.3e-8`.

The [M3.1 model definition](benchmark.json) pairs each encoder’s R-off and R-on arms. Report R-on minus R-off AUROC per dataset and seed. Both arms process chronological batches. For GraphMixer and DyGFormer on ATLAS, each batch has at most 200 events. This bounds memory when many events share a timestamp. Their samplers admit only events strictly earlier than each query. Poštuvan’s TGN keeps timestamp groups together for its memory updates. Both arms use the [shared splits](../benchmarks/m3-benchmark-v1.json), validation checkpoint grid of epochs 1, 3 and 5, and up to 100 daily alerts. The [shared launcher](../benchmarks/README.md#recreate-both-benchmark-tables) produces `paired-results.json`.

For a synthetic training test, install the [review environment](../benchmarks/README.md#install) and [pinned source trees](../benchmarks/README.md#install-the-graph-baseline-sources), then run the six-arm CPU readiness check.

```sh
.venv/bin/python -B R-Benchmark/check_models.py
```

The check starts each pair from the same seed, fits on 384 synthetic interactions and scores the next 16. It checks for finite scores, accepted swaps in the R-on arm, distinct scores between arms and genuine TGN memory updates. Use `--model TGN`, `--model GraphMixer` or `--model DyGFormer` to check one pair.

## Model interface

Use `create_model` with zero node features, padded edge features and a strictly earlier neighbor sampler. `prepare_r` accepts zero-based chronological training bounds and a Boolean `r_on`. Both arms receive the same ordinary contrasts. R-on adds the M1 auxiliary loss with weight 0.5 on eligible other-relation swaps. GraphMixer reads 20 recent tokens and DyGFormer reads up to 31 prior interactions. For ATLAS pass the prepared node types and 1,000 ticks per second so the swap planner preserves endpoint types and uses the dataset clock. [Model adapters](models_r.py) · [M1 donor matching](../tools/m1_cert_r.py)

Call `training_loss` once per chronological batch, backpropagate and step the optimizer. Detach TGN memory after each step and reset or replay it when starting an epoch or restoring a checkpoint. During evaluation use genuine history and negative compatibility logits. For streaming TGN replay, pass genuine one-based edge IDs to `logits` to advance memory after scoring each batch. The synthetic check establishes model readiness. The shared input files are prepared. Benchmark training and evaluation are complete. [Benchmark protocol](../docs/benchmarking/03-1-Cross-Relation-Benchmark.md)

## Shared benchmark data

Use the [shared download and preparation instructions](../benchmarks/README.md#obtain-the-frozen-inputs). Both benchmarks read `local_data/m3-benchmark-v1/{cert,atlas,spedia}/observations.npz`. Slice the arrays at the [manifest](../benchmarks/m3-benchmark-v1.json)’s zero-based, half-open boundaries. Each event has a source clock, one-based source and destination IDs with zero reserved for padding, and zero-based relation and action codes. CERT includes its removable-media fields. ATLAS uses a shared node namespace and a separately indexed node-type array. Construct model-specific features from the ordered training observations and keep tied events together for replay.

The evaluator reads the adjacent `evaluation.npz`. CERT and SPEDIA labels align by event row. ATLAS labels align by one-based node ID and apply to nodes incident within each evaluation split. The evaluator file also holds alert tie keys and the available case or scenario memberships. Keep all six files in ignored local storage.

[Verified result record](results.json) · [M3 report tables](../docs/milestones/03-Benchmarking-and-Paper.md#benchmark-results)

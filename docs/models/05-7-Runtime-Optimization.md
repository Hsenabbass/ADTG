# 5.7 — Runtime optimization

**Disposition (26 November 2026):** The owner removed 5.7 from the active M5 scope. The runtime review supports handing off the current CPU implementation. [5.6 pilot measurements](05-6-Pilots-and-M6-Handoff.md#pilot-results) · [proposed model design](05-1-Design-and-Development-Contract.md)

## Runtime assessment

The matched 10K mechanics run took 2.89 seconds of training on CPU versus 11.17 seconds on Apple GPU. The exploratory 50K and 100K runs with 20 passes and four validation checks finished in about 6 minutes 9 seconds and 10 minutes 45 seconds on the Mac CPU. The largest observed peak process memory was about 4.40 GB, within the 8 GiB pilot ceiling. Those measurements support local development at these sizes. [CPU and GPU pilot](05-6-Pilots-and-M6-Handoff.md#pilot-results) · [Archived diagnostics](../../verification/m6_mac_v2_diagnostics.json)

M6 measures the complete validation workload to budget the comparisons. Each validation check currently restores a checkpoint and rebuilds its history index. If replay threatens that budget, the first candidate is to reuse the weight-independent index and reset the replay cursor for each checkpoint. Any M6 speedup must preserve causal replay, the scored event IDs and scores within the declared tolerance before the evaluation freeze. M7 can consider larger changes after reviewing the measured costs. [6.1B readiness](../evaluation/06-1-Comparison-Readiness.md#61b--integrated-readiness-after-m5) · [M7 extension plan](../../Plan/Milestones/07-Analysis-and-Extensions.md)

## Version 1 record

The implementation, dates, results and acceptance below apply to the first version.

**Updated** 16 November 2026

**Status** Implemented and locally verified. Accepted by the project owner on 16 November 2026.

**Contributor** Codex (planning, implementation and verification)

[GitHub issue #41](https://github.com/Hsenabbass/ADTG/issues/41) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [M5 report](../milestones/05-Model-Development.md) · [5.6 measurements](https://github.com/Hsenabbass/ADTG/blob/a52aa7b81cc5974468f37fd3bf057b29014971c9/docs/models/05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results)

## Goal

Make the existing model faster to train and score. Use the Gate F timings as the baseline, verify that each speedup preserves the comparison, and pass measured costs to 5.6 for the M6 handoff.

## Work in order

1. **Start with history retrieval.** The current older-history selection can scan a long prefix to retain a small number of records. Try indexed selection and bounded reuse of repeated history queries or feature construction. Check results against the current scan before timing. [History retrieval](../../src/models/history.py)
2. **Batch model calls within existing optimizer blocks.** Construct examples in chronological order and commit only complete groups of genuine observations. Batch the resulting inputs while weights are fixed. Preserve each objective's eligible-target denominator and the original update boundaries. [Training loop](../../src/models/reference_training.py)
3. **Measure training and scoring separately.** Repeat the matched Gate F windows on the same local device and settings. Measure history preparation, model work, replay, wall time and peak memory. After those checks, use a proposed 10K-target, one-epoch mechanics run and a 10K-target frozen scoring pass to estimate end-to-end costs. Declare the population and resource limit before running. Keep all earlier observed events available to replay. [Preflight recipe](https://github.com/Hsenabbass/ADTG/blob/a52aa7b81cc5974468f37fd3bf057b29014971c9/docs/models/05-6-Pilots-and-M6-Handoff.md#what-the-preflight-measures)

## Equivalence and exit evidence

For the same input and seed, require the same retained histories, visible inputs, contrast and donor decisions, coverage counts and optimizer boundaries. Check losses, gradients, updates and restored scores within declared numerical tolerances. A lookup can be reused only when its keys capture the inputs that determine the result, including the relevant cutoff and history configuration. Batching changes how computations are grouped. The block update still uses the same inputs and fixed parameters, with each loss normalized over its own eligible targets. Test exact discrete agreement and numerical agreement separately.

Record before/after timings, memory, failed attempts, equivalence checks and remaining bottlenecks. Send that evidence to [5.6](05-6-Pilots-and-M6-Handoff.md) for the readiness decision. If a speedup changes retained evidence, donor sampling, the encoder or the training schedule, record it as a candidate for validation in [6.2](../evaluation/06-2-Validation-Tuning-and-Selection.md). The 5.7 timing work uses fixed settings and makes no quality-selection decisions.

## How the implementation preserves the inputs

Older records are still selected by seeded priority with event index as the tie-breaker. The index divides each chronological posting into blocks of 64. It stores the priority order of each complete block as byte offsets and sorts only the eligible prefix of the last partial block. Each list skips the excluded pair when retrieving a user or computer remainder. The heap holds the first remaining eligible record in each list, so its minimum is the next record the direct scan would choose. A record ranked below the requested quota in its scope cannot make the combined selection. Enough records in its own scope already outrank it. Taking up to the quota per scope before merging therefore gives the same result. The index still inspects eligible block heads and can examine multiple records in a block if many are excluded.

Two per-replay caches keep up to 8,192 event records and 128 relation contexts. A record's earlier history depends on its indexed event, expansion flag and replay configuration. A context depends on the relation, cutoff, source pair and recipient pair. Every public context query checks the cutoff before reading a cached value. Those keys keep the result valid when seeking back to an earlier epoch. Feature reuse includes the vocabulary and input mask. Epoch-dependent candidate draws and learned tensors are rebuilt by the normal sampler and model.

Training builds inputs and commits genuine timestamp groups in order. It sends up to 32 targets at a time through the model, flushing pending targets before the same optimizer boundary as before. In exact arithmetic, summing the chunk gradients at fixed weights gives the same block gradient for each objective. Each objective still divides by its own eligible-target count before the gradients are combined and clipped.

Frozen scoring verifies the supplied batch against the next indexed rows, including its final timestamp boundary. It constructs each group's inputs before advancing the replay cursor to the next group. The model can then score several groups together because those inputs contain their fixed earlier histories and scoring has no learned state updates. The caller-visible cursor advances after a successful batch and rolls back on failure. Completed earlier batches retain their scores. Prefix-only replay verifies the entire supplied span and advances once to its end. The inference-disruption diagnostic continues to score one timestamp group at a time.

## Benchmark population and limits

Replay the same three Gate F windows on CPU and Apple MPS using float32, four CPU intra-op threads, one inter-op thread and MPS fallback disabled. Match the prepared dataset, seed, input and model settings, window boundaries and optimizer blocks. Compare the optimized measurement with the historical [Gate F profile](https://github.com/Hsenabbass/ADTG/blob/a52aa7b81cc5974468f37fd3bf057b29014971c9/docs/models/05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results). The comparisons measure the combined effect of retrieval, reuse and batching.

The mechanics run uses the proposed model, one CPU epoch and one frozen scoring pass on about 10,000 training targets. Start at the same whole-group block as the 50% profile and extend to the end of the timestamp group containing the 10,000th target. Read all earlier observations as history. The benchmark opens no validation or held-out files. Scores on training targets measure throughput. The timing excludes annotation joins, metrics and final prediction-file writes.

Run workers serially. The local cap is 900 seconds for each short profile worker and 3,600 seconds for the mechanics worker, with 8 GiB ceilings on sampled process-tree memory, MPS driver allocation and new output size, and a 15 GiB free-disk floor. Output stays local under `local_outputs/issue57_2026-11-16/`. Each worker writes configuration, timings, matching digests and status to `summary.json`. The provenance file records the base revision and modified source hashes.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=4
# Set PREPARED to the M4 prepared directory and OUTPUT to a new local output root.
for pair in 5:cpu 5:mps 50:mps 50:cpu 95:cpu 95:mps; do
    position=${pair%:*}
    device=${pair#*:}
    python -B -m src.eval.gate_f_preflight --prepared "$PREPARED" \
      --output "$OUTPUT/${position}_${device}" --device "$device" --position "$position" --seconds 900
done
python -B -m src.eval.gate_f_preflight --prepared "$PREPARED" \
  --output "$OUTPUT/mechanics_cpu" --position 50 --mechanics-targets 10000 --seconds 3600
```

## Matched-window results

Every row contains 256 training and scoring targets. Times are in seconds and exclude loading and index construction. Frozen scoring uses a reloaded checkpoint and the training window. These before/after samples were collected on different days. The late CPU baseline crossed a sleep/wake cycle.

| Position | Device | Variant | Training before → after | Scoring before → after |
|---|---|---|---:|---:|
| 5% | CPU | Reference | 31.18 → 13.88 | 5.42 → 3.82 |
| 5% | CPU | Proposed | 36.15 → 16.02 | 5.42 → 3.86 |
| 5% | MPS | Reference | 66.35 → 15.77 | 14.23 → 4.17 |
| 5% | MPS | Proposed | 50.88 → 17.63 | 10.72 → 3.97 |
| 50% | CPU | Reference | 87.02 → 30.42 | 25.92 → 10.41 |
| 50% | CPU | Proposed | 93.84 → 33.17 | 25.94 → 10.41 |
| 50% | MPS | Reference | 114.49 → 31.01 | 34.18 → 10.84 |
| 50% | MPS | Proposed | 104.90 → 35.02 | 31.49 → 10.85 |
| 95% | CPU | Reference | 152.24 → 40.94 | 76.53 → 15.36 |
| 95% | CPU | Proposed | 165.60 → 43.95 | 56.16 → 15.40 |
| 95% | MPS | Reference | 180.92 → 41.42 | 66.32 → 15.74 |
| 95% | MPS | Proposed | 172.57 → 44.59 | 62.48 → 15.61 |

The proposed model trained **2.26–3.77 times faster on CPU** and **2.89–3.87 times faster on MPS**. Its frozen scoring was **1.41–3.65 times faster on CPU** and **2.70–4.00 times faster on MPS**. CPU was slightly faster than MPS for both variants in each optimized window. On the midpoint CPU proposed run, history retrieval, event contrast construction and donor search fell from 71.51 to 22.33 seconds and still used 67% of training time. The peak sampled process-tree memory across the six workers was 4.61 GiB. MPS driver allocation separately peaked at 3.15 GiB, up from 0.24 GiB in Gate F. Larger batches trade device memory for fewer model calls.

All twelve before/after profiles matched preparation, population, configuration, initial weights, sampled event and donor plan digests, optimizer boundaries and coverage totals for eligible, contrast and auxiliary targets. The largest change in any reported mean event or auxiliary loss was below 0.00000010. The saved profiles report score counts and timings. Score equivalence is checked separately on controlled fixtures.

## 10K mechanics result

The CPU worker processed exactly 10,000 targets at training-relative offsets 912,664 through 922,663. It completed 40 optimizer updates and scored the same 10,000 training observations with a restored checkpoint.

| Phase | Measured time |
|---|---:|
| Load and build index | 17.07 seconds |
| Train one epoch | 21 minutes 10 seconds |
| Frozen scoring | 5 minutes 50 seconds |
| Whole worker | 27 minutes 19 seconds |

Peak sampled process-tree memory was 4.46 GiB. All 10,000 targets were eligible for the event loss, with 30,000 event contrasts. The common auxiliary objective used 1,274 of those targets (12.74%). History retrieval, contrast construction and donor search used about 67% of training time. This window measures local mechanics and cost. Model quality belongs in M6. The later [5.6 audit](https://github.com/Hsenabbass/ADTG/blob/a52aa7b81cc5974468f37fd3bf057b29014971c9/docs/models/05-6-Pilots-and-M6-Handoff.md#verified-results) measures strict shuffle and records the readiness package.

## Verification

The full regression suite passed 180 tests with native Apple MPS access and fallback disabled. The new coverage checks indexed retention against a direct scan across full and partial blocks, excluded pairs and replay resets. The gradient test compares group-spanning batches against the direct two-objective calculation at relative tolerance 0.00002 and absolute tolerance 0.000001. Frozen scoring matches single-group evaluation within relative tolerance 0.00001 and absolute tolerance 0.000001. The failure fixture checks that a failed batch leaves the cursor reusable. [History tests](../../tests/test_history_and_contrasts.py) · [Gradient tests](../../tests/test_reference_controls.py) · [Scoring tests](../../tests/test_reference.py)

## Second optimization pass on Mac CPU

The follow-up profiles event and donor preparation on the same 256-target midpoint block. The first profile identified three recurring costs. Selecting the older records took about 10 seconds under the profiler, constructing feature trees about 12 seconds, and canonicalizing model-visible trees about 10 seconds. The follow-up profile reduced those totals to about 5, 9 and 8 seconds respectively. These are instrumented cumulative times. Use the uninstrumented two-epoch measurements below for wall-clock comparisons.

- **Select sparse histories directly.** Count the eligible older rows by subtracting the excluded pair's count from the posting prefix. If the result fits within the quota, keep every eligible older row. The existing rank lookup identifies those rows in timestamp order. If more rows qualify than can fit, use the existing priority order. The final result still sorts the selected records chronologically.
- **Reuse summaries and comparisons.** Cache a record's summary features by mask. The record already defines its anchor time and all three observed summaries, and the summary encoder uses neither the parent nor the donor's recipient. Continue rebuilding parent-relative and remapped features. Cache the exact separated and joint comparison tuples per relation context, keyed by vocabulary and mask. The comparison still includes the event's current fields and every active branch, including multiplicities.
- **Keep some genuine inputs across epochs.** A multi-epoch trainer retains the first genuine inputs that fit within a total budget of 180,000 root and record occurrences. This is an upper bound on retained tree size, measured in occurrences. The audit reports process memory separately. Reuse is local to one replay and one sampler. The sampler first verifies the target against the live replay cursor. The same indexed event under the same replay configuration has exactly the same strict prefix on every epoch, so its genuine history and features can be reused. Candidate searches still use the epoch-specific seed, and the model still computes activations and gradients each time.

For timing, run two proposed-model CPU epochs on the same complete groups near the training midpoint. The first epoch begins with empty feature and history caches, and the second continues with the same optimizer and caches while replay resets. Compare the previous and optimized implementations on the same roughly 1K targets, then run the optimized implementation on the same 10K targets as the earlier mechanics run. Times cover training with four CPU intra-op threads and one inter-op thread, with load and index costs tracked separately. Both runs use only training observations, a 900-second worker cap for 1K, a 3,600-second cap for 10K, and the same resource ceilings as the first pass. Local reproduction scripts, source hashes, profiler output and exact epoch audit records are under `local_outputs/issue57_pass2/`.

### Matched cold and warm comparison

The 1,024-target request expanded to 1,030 targets to finish an equal-time group. The previous and optimized runs used identical populations, initialization and epoch-specific draws.

| Epoch | Previous training | Optimized training | Time saved | Preparation before → after |
|---|---:|---:|---:|---:|
| 1, cold | 128.41 s | 109.04 s | 15.1% | 87.08 → 66.91 s |
| 2, warm | 127.17 s | 110.47 s | 13.1% | 85.75 → 66.53 s |

The whole two-epoch worker fell from 273.55 to 236.47 seconds. Peak sampled process memory rose from 4.25 to 4.71 GiB. The warm epoch reused 208 genuine inputs. A warm epoch draws different contrasts from the cold one, and these measurements combine several changes. The elapsed times show a gain against the corresponding previous epoch and little additional warm-epoch advantage on this window.

Both optimized epochs produced byte-identical model weight tensors compared with the previous implementation. The training audits, including event and donor plan digests, rejection and coverage counts, optimizer boundaries, and auxiliary margin summaries, also matched exactly. Timing fields and cache counters were compared separately.

### 10K cold and warm on Mac CPU

| Phase | Measured time | Auxiliary targets |
|---|---:|---:|
| Previous epoch 1 | 21 min 10 s | 1,274 |
| Optimized epoch 1, cold | 17 min 23 s | 1,274 |
| Optimized epoch 2, warm | 17 min 38 s | 1,305 |

Both optimized epochs processed all 10,000 targets and completed 40 optimizer steps each. The cold run took 17.9% less training time than the earlier local 10K run on the same rows. Its initial weights, sampler and optimizer digests, and mean losses matched the earlier run. The earlier worker used a disposable single-group warmup. The follow-up started training with a fresh index and caches, so the 1,030-target comparison above provides the closest controlled timing comparison.

Loading, indexing and both optimized epochs took 35 min 19 s in total. Peak sampled process memory was 4.84 GiB. Scoring and validation were outside this timing. The cache replayed 208 genuine inputs in epoch 2. The extra warm epoch was 15 s slower than the cold epoch. With a different set of sampled contrasts, this gives no evidence of a separate end-to-end warm-cache gain. The main observed savings come from the retrieval and feature/comparison work shared across both runs. A linear projection from these timings puts 50K at about 87–88 minutes per epoch on this Mac before scoring. Throughput can vary with the selected histories.

The full regression suite passed 181 tests with native Apple MPS access after the second pass. The added fixture compares cached and uncached event and donor plans across two epochs. It also checks the exact visible comparison keys and rejects cache access for a target outside the current replay group.

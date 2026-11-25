# 5.6 — Integrated pilots and M6 handoff

[Issue #36](https://github.com/Hsenabbass/ADTG/issues/36) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 26 November 2026. **Version 2 status:** CPU and Apple GPU pilots verified locally. The owner accepted the M5 handoff on 26 November after documentation review. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Measure local fit and scoring costs, verify portable checkpoints, and see how often the proposed model can find an acceptable replacement for the other history. Read the method, then the device and swap measurements, then the handoff. [Approved starting settings and limits](05-1-Design-and-Development-Contract.md#f--local-preflight-and-handoff)

## Version 2 pilot method

The pilot uses an 18 GB Apple M3 Pro on macOS 26.6.2, CPython 3.14.5 and PyTorch 2.9.1. Use the full CERT preparation so the window matches the [Version 1 benchmark](05-7-Runtime-Optimization.md#10k-mechanics-result). Fit one epoch on 256 targets at training offsets `[912664, 912920)`, then on 10,000 targets at `[912664, 922664)`. Both windows contain complete timestamp groups and use all permitted earlier history. Only warmup and training observations enter these runs.

Both devices use float32, four host threads, one inter-op thread, seed 42, the same initialization, and the same CPU history index and sampling logic. On the Apple GPU the model's tensors, forward and backward passes, and optimizer operate on MPS, Apple's GPU backend for PyTorch. Automatic CPU fallback is disabled. Training retains the approved defaults, including a cap of 16 search attempts per swap. CPU and GPU workers run serially. Each fit saves initial and final weights and its audit. Separate scoring workers check the file hashes, reconstruct the earlier prefix and restore the checkpoint for the same rows. Compare scored IDs and score values, plus the initial weights and sampling outcomes. An absolute score tolerance of 0.00001 allows for finite-precision differences across independent fits.

Training time adds sampling and optimizer time for one epoch. It excludes table loading, index construction, checkpoint I/O and frozen scoring. Whole-fit worker time includes those fit setup and save costs. Sampled peak process memory includes history preparation. PyTorch's GPU driver allocation is measured separately. Both use the Mac's shared memory and should not be added. Resource checks run at processing and artifact boundaries under the 5.1 time, memory and disk limits.

### Search review after 256 targets

At the approved cap, the CPU and GPU agreed on all outcomes. For session targets, 63 of 135 received a swap and eight lacked other history. For device targets, 6 of 121 received a swap and all had other history. The remaining 179 targets hit the cap, and every rejected candidate failed the occupancy or volume check.

To review that imbalance before scaling, replay the same window with no model fit. For each relation, take the first 12 targets whose original search hit the cap. Resample using a 256-candidate limit with the same seed and epoch. This wider diagnostic found a replacement for five session targets and seven device targets. It shows that some valid matches are missed at the approved cap. The sample is a deliberately selected set of misses. The check does not estimate the effect of raising the cap across CERT. Keep the cap at 16 for the matched timing run and carry the imbalance into the handoff.

## Version 2 pilot results

| Targets | Fit device | Training time | Whole fit worker | Peak process RAM | Peak GPU driver allocation |
|---:|---|---:|---:|---:|---:|
| 256 | CPU | 0.09 s | 14.04 s | 3.02 GiB | — |
| 256 | Apple GPU | 0.89 s | 15.15 s | 3.14 GiB | 28.1 MB |
| 10,000 | CPU | 2.89 s | 18.74 s | 3.07 GiB | — |
| 10,000 | Apple GPU | 11.17 s | 25.56 s | 4.32 GiB | 38.0 MB |

At 10,000 targets, the CPU spent 2.60 seconds building histories and examples and 0.29 seconds on optimization, including tensor preparation. On GPU that split was 2.66 seconds and 8.51 seconds. This local run favors CPU. The earlier optimized Version 1 CPU epoch took 17 minutes 23 seconds on the same rows. The models build different inputs and exercises. The timing measures cost under each design.

Both devices used all 10,000 targets in the ordinary exercise and made 39 optimizer updates. They found the same 4,241 eligible R swaps. The table divides accepted swaps by all targets of that relation in the measured window.

| Target relation | Targets | Successful swaps | Share | Other history empty | Hit attempt cap |
|---|---:|---:|---:|---:|---:|
| Session | 6,394 | 3,922 | 61.3% | 465 | 2,007 |
| Device | 3,606 | 319 | 8.8% | 0 | 3,287 |
| Total | 10,000 | 4,241 | 42.4% | 465 | 5,294 |

Fresh processes restored each checkpoint and scored the same original event IDs. Starting weight digests and the sampling outcome logs matched across devices at both sizes. The maximum score difference between the two independently fitted models was about 0.00000012 on 10,000 targets. Scoring took 1.70 seconds on CPU and 16.23 seconds on GPU, excluding setup. Reloading the same 256-target GPU checkpoint on CPU gave a maximum CPU-to-GPU difference of about 0.00000006. Both checks were within the declared tolerance.

The fit, scoring and lookup-review workers used 3 minutes 4 seconds of combined active time and about 0.71 MB of local artifacts. Peak process memory stayed below 8 GiB. The run added zero validation trials. The full preparation manifest SHA-256 was `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`. The run used the [pilot runner](../../tools/check_one_hop_pilot.py) at SHA-256 `381516dec02cde3f39143921e26a08aa41665ca2e97ba0e244b2a466c6d179e7`. The git-ignored local output root `local_outputs/issue56_v2_2026-11-25/` contains the per-device summaries, exact configuration and source hashes, score and checkpoint hashes, the search review and `summary.json`.

## Version 2 handoff

| Handoff item | Accepted evidence and next check |
|---|---|
| Proposed model | Use the current CPU implementation with separate one-hop histories and one anomaly score. The fixtures check strict chronology, train-only vocabularies, the two loss terms and checkpoint replay. [Design](05-1-Design-and-Development-Contract.md) · [Integrated checks](05-5-Correctness-and-Dependency-Probes.md) |
| Cost and reproducibility | Use the measured CPU and GPU pilot costs to plan complete validation. Use the saved preparation, configuration and artifact hashes to reproduce the pilot. The owner deferred further optimization to 6.1B if the budget requires it, and to M7 for larger changes. [Runtime review](05-7-Runtime-Optimization.md#version-2-runtime-assessment) |
| Swap eligibility and controls | Keep the measured 61.3% session and 8.8% device rates in view. Recheck common eligibility and donor differences for M6 comparisons under M3. A matched swap-off reference still receives both genuine histories. The end-to-end learning limit identified by the controlled probe remains open. [Swap audit](05-4-Cross-Relation-Objective-and-Controls.md) · [Pairing result](05-5-Correctness-and-Dependency-Probes.md#what-learned-and-what-did-not) |
| Prior development exposure | The matched mechanics pilot used training observations for fit and scoring. The separate exploratory series had four Version 2 fits and 15 checkpoint evaluations on the same enriched 1,000-event validation sample. Carry those exposures into the M6 ledger. [Run archive](../../verification/m6_mac_v2_diagnostics.json) |

The accepted M5 scope covers the proposed implementation and bounded readiness. [6.1B](../evaluation/06-1-Comparison-Readiness.md#61b--integrated-readiness-after-m5) owns the comparison matrix, control feasibility and resource budget. M6 also owns formal selection and the held-out freeze. Independent reproduction remains scheduled for M8.

## Version 2 reproduction

```sh
# PREPARED is the local manifest-backed CERT directory. OUTPUT is a new local output root.
export PYTORCH_ENABLE_MPS_FALLBACK=0
for device in cpu mps; do
  python -B -m tools.check_one_hop_pilot fit --device "$device" --size 256 \
    --prepared "$PREPARED" --output "$OUTPUT/256_$device" --seconds 240
done
for device in cpu mps; do
  python -B -m tools.check_one_hop_pilot score --device "$device" --size 256 \
    --prepared "$PREPARED" --output "$OUTPUT/256_$device" --seconds 240
done
# Review swap outcomes before repeating the two loops with size 10000,
# fresh output directories and 450 seconds per worker.
python -B -m tools.check_one_hop_pilot score --device cpu --size 256 \
  --prepared "$PREPARED" --output "$OUTPUT/256_mps" --seconds 120
```

The [pilot runner](../../tools/check_one_hop_pilot.py) writes checkpoints and audits to the local git-ignored output directory. Model inputs, local training-window scores and weights stay on the Mac. The full regression suite passed 225 tests with native Apple GPU access and CPU fallback disabled. This includes a new fixture that compares CPU and GPU weight updates and scores from a restored GPU checkpoint. [Backend test](../../tests/test_one_hop_training.py)

## Version 1 record

The implementation, dates, results and acceptance below apply to the first version.

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Gate F and the bounded readiness check are complete and locally verified. Accepted by the project owner under the bounded scope.

**Updated:** 16 November 2026

**Contributors:** Codex (planning, preflight and readiness verification).

**Review:** The project owner accepted 5.6 and the bounded M5 scope on 16 November 2026 and authorized milestone closure.

**GitHub:** [#36](https://github.com/Hsenabbass/ADTG/issues/36) — local evidence recorded here.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md)–[5.5](05-5-Correctness-and-Dependency-Probes.md).

The [Gate E design](05-1-Design-and-Development-Contract.md#gate-e-approved) and [Gate F preflight limits](05-1-Design-and-Development-Contract.md#gate-f-approved) govern this work. Start with the [bounded readiness check](#bounded-readiness-after-57) and the [closure decisions](#control-dispositions-for-approval). The preflight and earlier runtime estimates are retained below.

## Goal and entry condition

Verify that the matched reference and proposed models can train, save, reload and score within measured limits on a complete short block of real observations. Check whether strict shuffle can run on that block. M6 evaluates detection quality.

Before expensive runs, verify the design/budget record, causal/sampler checks, reference/checkpoints and required controls. Reuse prepared data and actual manifest identity; preserve M4 artifacts and independent full/pilot preprocessing.

## Preflight and later run budget

- [x] Use the [8-hour Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved) to compare CPU and Mac GPU on the same chronological training blocks. Record time, memory, backend limitations and shuffle coverage. Keep it separate from the fixed pilot and full-validation candidate runs.
- [x] Set limits for the bounded check using 5.7 timings. Audit strict shuffle on the same fitted block and measure fresh-process replay.
- [ ] Set the training-size ladder, epochs, seeds, checkpoint exposure, diagnostics and retry limits in M6. Preserve the M3 evaluation populations unless a prospective amendment is adopted. Pilot AP/AUROC remain undefined because the pilot has no positives.
- [ ] In M6, budget checkpoint replay and inference disruption separately from selection. Retain cumulative validation exposure, failures and repairs. Cross-machine reproduction of a final result remains M8.

### What the preflight measures

Use seed 42, epoch 1, all three input views, 256-target optimizer blocks and chunks of up to 32 targets. A block can be smaller to keep a timestamp group together, or larger if one timestamp group exceeds the block size. Use one complete block containing each of the 5%, 50% and 95% training positions. One block per position is a short cost sample. The full prepared training stream supplies the index and the genuine earlier prefix.

For each device and window, run the reference and proposed variant. Warm up each device with the first timestamp group on disposable weights. Reset to the matching initialization, replay the earlier prefix, then run the normal training step. Save and reload a disposable checkpoint, restore the same prefix and time frozen scoring on the training window. Alternate device order by position. Compare the initialization, event-plan and optimizer digests across devices, plus the common auxiliary plan for the proposed model. Time host retrieval and donor search, sampled tensor packing and uploads, the remaining training work, and file I/O. The tensor timings include host packing and dispatch, so they do not isolate raw GPU transfer time.

For coverage, scan the first 4,096 pilot training targets in order, including the rest of the last timestamp group if needed. Apply the same event contrasts and strict shuffle policy as training, with the declared pilot warmup. For each accepted event contrast, check the corresponding shuffle path for the changed endpoint, timestamp or action. An empty other slot can stay empty. A required path that fails disqualifies the strict shuffle on that stream and seed. The audit continues past failures to show their spread across relations and paths. It is a prefix audit, so successful paths do not establish full coverage.

Only the manifest-backed warmup and training observations are read. The runner saves aggregate counts, timings, configuration and matching digests locally. It deletes disposable checkpoints after reading them. [Preflight runner](../../src/eval/gate_f_preflight.py) · [Gate F limits](05-1-Design-and-Development-Contract.md#gate-f-approved)

### CPU and Mac GPU results

Both devices completed all three matched windows. Each row covers 256 targets, one optimizer update and frozen scoring of the same 256 observations. Training and scoring times below are in seconds, with index setup, prefix replay and checkpoint I/O timed separately.

| Training position | Variant | CPU training | GPU training | CPU scoring | GPU scoring |
|---|---|---:|---:|---:|---:|
| 5% | Reference | 31.18 | 66.35 | 5.42 | 14.23 |
| 5% | Proposed | 36.15 | 50.88 | 5.42 | 10.72 |
| 50% | Reference | 87.02 | 114.49 | 25.92 | 34.18 |
| 50% | Proposed | 93.84 | 104.90 | 25.94 | 31.49 |
| 95% | Reference | 152.24 | 180.92 | 76.53 | 66.32 |
| 95% | Proposed | 165.60 | 172.57 | 56.16 | 62.48 |

GPU training took 1.04–2.13 times as long as CPU training. CPU training took 0.122–0.647 seconds per target after prefix replay. On CPU, history retrieval, contrast construction and donor search accounted for 57–84% of training time. Tensor packing took 3.1–6.5 seconds per CPU block and 6.1–10.2 on GPU. The remaining work includes the model, backward pass, optimizer and training audit. Full training load and checks took 1.4–1.6 seconds, indexing 15.3–15.9 seconds, bare prefix commits 0.03–0.57 seconds, and disposable checkpoint write plus read under 0.03 seconds.

Peak sampled process-tree memory was 3.18 GiB on CPU and 4.91 GiB on GPU. Peak MPS driver allocation was 0.24 GiB and is recorded separately because the Mac uses shared memory. No GPU fallback or unsupported operation was observed. The fixture parity checks passed. For each measured variant and window, the initial weights, event contrasts, optimizer boundary and applicable donor-plan digests agreed across devices. The largest absolute difference in the mean event or auxiliary loss was 0.000000155. The proposed variant had 28, 10 and 9 common auxiliary targets in the three windows.

The host logged sleep and wake during the late CPU worker. AC power was observed during the later GPU worker. These are active timing samples under local conditions. The late comparison is particularly sensitive to that change. The early and midpoint runs independently favor the CPU for this workload.

### Pilot donor coverage

The seed-42 audit replayed all 39,008 warmup events and checked the first 4,096 of 225,251 pilot training targets in order. This was 1.82% of the training stream. All checked targets had a usable event contrast. The common auxiliary population requires two different other-relation replacements and one same-relation replacement. It covered **392 targets (9.6%)**. The strict shuffled path check includes targets whose empty other slot could stay empty.

| Target relation | Targets checked | Common auxiliary targets | All required shuffle paths available |
|---|---:|---:|---:|
| Session | 3,069 | 229 | 1,876 |
| Device | 1,027 | 163 | 0 |
| **Total** | **4,096** | **392** | **1,876** |

The table below counts failed paths over examined paths. A target can fail more than one path. T had one fewer path because the first training timestamp had no earlier training timestamp to use as a contrast.

| Target relation | Genuine event | Changed endpoint (S) | Changed time (T) | Changed action (C) |
|---|---:|---:|---:|---:|
| Session | 638 / 3,069 | 979 / 3,069 | 611 / 3,068 | 638 / 3,069 |
| Device | 443 / 1,027 | 1,027 / 1,027 | 500 / 1,027 | 443 / 1,027 |

In total, **2,220 targets (54.2%)** had a required path fail, with 5,279 failed paths out of 16,383. For every device endpoint-change path, all 32 attempted donor pairs failed the availability and volume signature check. This establishes failure under the approved search cap, which leaves unexamined pairs unresolved. An action contrast reuses the genuine event's replacement, so every failed genuine path also failed its action path. The strict shuffled pilot is unavailable at these settings and seed. Full-development coverage remains unmeasured. Keep the strict failure rule for any later run.

The donor audit took 2 minutes 58 seconds and peaked at 0.82 GiB process-tree memory. The matched workers and donor audit took about 33 active minutes in total, plus runtime checks. The real-data workers all completed within the time, memory and disk limits. The observed failures are sampler outcomes, which the audit was designed to count.

<details>
<summary>Reproduction and local evidence</summary>

Run in the isolated [reference environment](../../requirements-reference.txt), using a new local output directory. The commands use one worker at a time. The two synthetic parity tests check logits and restored scores with relative tolerance 0.0001 and absolute tolerance 0.00001, gradients with relative tolerance 0.0005 and absolute tolerance 0.00003, and proposed event and auxiliary losses with absolute tolerance 0.0001. The profiled workers set four CPU intra-op threads and one inter-op thread.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=4
python -B -m pytest -q -p no:cacheprovider -rs \
  tests/test_reference.py::test_cpu_and_mps_fixture_logits_gradients_and_checkpoint_scores \
  tests/test_reference_controls.py::test_auxiliary_step_on_apple_gpu

# Set PREPARED to the existing M4 prepared directory and OUTPUT to a new local path.
mkdir -p "$OUTPUT"
for pair in 5:cpu 5:mps 50:mps 50:cpu 95:cpu 95:mps; do
  position=${pair%:*}
  device=${pair#*:}
  python -B -m src.eval.gate_f_preflight --prepared "$PREPARED" \
    --output "$OUTPUT/${position}_${device}" --device "$device" --position "$position" --seconds 2390
done
python -B -m src.eval.gate_f_preflight --prepared "$PREPARED" \
  --output "$OUTPUT/coverage" --coverage-targets 4096 --seconds 7190
```

The local evidence is under `local_outputs/gate_f_2026-11-09/`. Each worker directory contains `summary.json`, and the parent contains the fixture and worker logs and `source.txt` with the starting revision and measured code hashes. The runner records the preparation manifest hash and verifies the two loaded partitions with the M4 loader. The second runner hash records a coverage-only change that preserves counts when a guard interrupts the scan. Resource limits apply at processing boundaries. The sample peaks can miss short spikes.

The host was an Apple M3 Pro on macOS 26.6.2. The environment resolved CPython 3.14.5, PyTorch 2.9.1, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, SciPy 1.18.1, psutil 7.2.2 and pytest 9.2.0. GPU access was unavailable inside the sandbox and succeeded when the approved local workers ran with native access.

The full regression suite passed **177 tests** with Apple GPU access and fallback disabled. Four preflight fixtures check whole timestamp blocks, equivalence to the normal optimizer update, coverage counts, and keeping the last complete group if a limit interrupts the audit. [Preflight tests](../../tests/test_gate_f_preflight.py)

</details>

### How to budget the next runs

For each variant, multiply the fastest and slowest matched training times per target by the split's training count and the planned epoch count. For each planned checkpoint, multiply the scoring time per target by the validation count. Add split loading, indexing, prefix replay, checkpoint I/O and an explicit margin for output writing and measurement uncertainty. This gives a planning range from three windows. It is neither a confidence interval nor a hard runtime bound.

The prepared pilot has 225,251 training and 96,521 validation targets. Full development has 1,825,644 training and 391,196 validation targets. Both use 39,008 warmup targets. Pilot score quality cannot select architectures because the pilot has no positives. [Prepared data](../data/04-1-Canonical-Data-Pipeline.md)

| CPU estimate in hours | Training per epoch | Scoring per checkpoint |
|---|---:|---:|
| Pilot reference | 7.6–37.2 | 0.6–8.0 |
| Pilot proposed | 8.8–40.5 | 0.6–5.9 |
| Full reference | 61.8–301.6 | 2.3–32.5 |
| Full proposed | 71.6–328.1 | 2.3–23.8 |

The estimates use the full-stream samples for both splits. Add loading, indexing and file I/O separately. This preflight measured bare prefix commits and training-window scoring. It did not measure the full validation adapter's group checks, prediction writing or metric evaluation. Those costs and any retry allowance need their own budget.

<a id="proposed-readiness-scope-after-57"></a>

## Bounded readiness after 5.7

The matched mechanics check uses one CPU epoch at seed 42. The fit population is the 256-target midpoint block used in Gate F. The scoring population is the next 256 training rows, extended through the final timestamp group if necessary. Replay uses all genuine earlier observations. Both populations come from the prepared training stream. Training and scoring use neither labels nor the validation or held-out files. Scoring later training rows verifies checkpoint mechanics without spending a quality-selection trial.

1. Load and verify the manifest-backed warmup and training observations. Fit the reference and proposed models using the same initial weights and event contrasts. Require one update per variant, measurable auxiliary supervision in the proposed fit, and identical optimizer-boundary digests.
2. Check strict shuffle on all fitted targets with the approved donor policy and cap. Count failures by relation, required path and reason. Keep this audit separate from the two fits.
3. Save checkpoints, coverage audits and scores. Start a new process, reload both saved checkpoints, and replay the full prefix for the scoring window with frozen parameters. Require the same target IDs and score values in both processes.

Each worker checks a 15-minute wall limit, an 8 GiB sampled RAM limit, a 512 MiB new-artifact limit and a 15 GiB free-disk floor at processing boundaries. The run uses Mac CPU with four intra-op threads and one inter-op thread. The two commands run serially. The output directory must be fresh. Keep the scored rows and checkpoints local. [Readiness runner](../../tools/check_m5_readiness.py)

```sh
# Set PREPARED to the existing M4 prepared directory and OUTPUT to a fresh local path.
python -B -m tools.check_m5_readiness fit --prepared "$PREPARED" --output "$OUTPUT"
python -B -m tools.check_m5_readiness restore --prepared "$PREPARED" --output "$OUTPUT"
```

### Verified results

On 16 November, the Apple M3 Pro CPU fit all 256 targets at zero-based training offsets `[912664, 912920)` and replayed the next 256 targets at `[912920, 913176)`. Both fits started from identical weights, used the same 768 event contrasts and made one optimizer update with identical target boundaries. The proposed fit exercised the cross-relation objective on 10 targets. Each fresh-process checkpoint reproduced exactly the 256 finite scores and their event IDs from the first process.

| Model | Fit time | Scoring in fit process | Scoring in fresh process |
|---|---:|---:|---:|
| Reference | 25.0 s | 7.6 s | 7.7 s |
| Proposed | 26.9 s | 7.4 s | 7.2 s |

The fit worker took 106.7 s including load/index, both fits, the donor audit and scoring. The fresh worker took 35.7 s including rebuilding the index. Peak sampled process RAM was 4.20 GB and 3.58 GB, respectively. Process-tree RAM was unavailable. All artifacts totalled 3.74 MB. These are mechanics costs for one block and one seed. Use the 5.7 10K measurements as the starting point for M6 resource planning.

Strict shuffle failed on **190 of 256 targets (74.2%)**. The table counts required paths separately, so one target can contribute to several columns. A C path marked unavailable depended on a failed positive path. The other failures reached the donor-search cap. Under Gate E this block cannot support a strict-shuffle fit.

| Relation | Audited targets | Targets with any failure | Positive failures | S failures | T failures | C failures |
|---|---:|---:|---:|---:|---:|---:|
| Session | 135 | 69 | 60 | 65 | 58 | 60 |
| Device | 121 | 121 | 101 | 121 | 88 | 101 |

The two runs used the full preparation with manifest SHA-256 `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592` and source revision `a5352095ee5cf87bec5b11ec2a90e4e9a85f1c35` plus the readiness runner (SHA-256 `9519774f95569cbcda0e90dbad39b2ec8d06f78350633c352fa06412c3d98b76`). The runtime was CPython 3.14.5 with PyTorch 2.9.1. Local output `local_outputs/issue56_readiness_2026-11-16/` contains the fit and restore summaries, exact model settings, fit audits, scores and the two checkpoints. The summaries record checkpoint and score hashes. The first attempt fit both models and audited donors, then failed safe checkpoint loading because the runner stored the PyTorch version object. The retry stored it as a plain string and kept weights-only loading enabled. The failed attempt and its artifacts are recorded in `local_outputs/issue56_readiness_2026-11-16_first_attempt/`. Both attempts used training observations only and add zero validation trials.

After the readiness run, the full regression suite passed **181 tests**, including Apple GPU parity checks with fallback disabled. The documentation self-test and repository documentation check also passed.

The bounded check establishes matched mechanics and local restore. The approved scope replaces the earlier pilot/full-development readiness and repeat-fit requirements for M5. Reduced validation or test populations still require a recorded M3 amendment before quality comparisons.

<a id="control-dispositions-for-approval"></a>

## Accepted control dispositions

- **Strict shuffled training.** Carry the failed coverage evidence to M6 and omit the strict shuffled fit from the initial runnable comparison matrix. Retain the proposed/reference pair, the same-relation control and a separately reported inference disruption where feasible. Limit the alignment-specific claim until a feasible matched shuffle is approved and run. The approved strict policy and its refusal to fall back to genuine context still apply.
- **Joint encoders.** Defer the two joint variants as a separate capacity-matched comparison. Limit claims about the benefit of S/T/C separation until that comparison is implemented and measured. The shared separated encoder is sufficient for the narrower reference/proposed question.

These dispositions govern M5 closure. M3 continues to require a shuffled-training control for M6. Any change to what M6 must compare belongs in a prospective protocol decision before selection.

## M6 entry package

| Item | Starting point |
|---|---|
| Model pair and formal contract | Use the S/T/C separated encoder with the 5.1 starting settings, identical inputs and optimizer boundaries. The reference uses auxiliary weight 0 and the proposed model starts at 0.5. Use 5.2's causal history and sampler, 5.3 checkpoint restoration and 5.4's matched controls. [Design](05-1-Design-and-Development-Contract.md#gate-e-approved) · [Tuning register](05-1-Design-and-Development-Contract.md#tuning-register) · [Integrated checks](05-5-Correctness-and-Dependency-Probes.md) |
| Population and tuning | Start with the planned 10K–50K local training study and AUB validation in M6. Set matched sampling, epochs, budgets and checkpoint cadence before quality comparisons. Preserve the full earlier replay context for sampled targets. Adopt any reduced evaluation scope prospectively and document incident coverage, daily metrics and the narrower inferential scope. |
| Cost and control feasibility | Use the 5.7 Mac CPU 10K estimate and measurements here. Check the actual AUB hardware and checkpoint portability during 6.1B. Apply the approved control scope and count the suitable donors for the chosen population before assigning a strict shuffled fit. [Optimization measurements](05-7-Runtime-Optimization.md#10k-cold-and-warm-on-mac-cpu) |
| Prior exposure | Keep M4's fixed-setting full validation in the ledger. The Gate F windows and donor audit, 5.7 real training windows, and this readiness pair and repetition are training-only mechanics. Synthetic development fixtures do not add real validation trials. [M4 runs](../baselines/04-4-Integration-and-Runs.md) · [Gate F](#preflight-and-later-run-budget) |
| Final evaluation | Agree practical usefulness and any course constraint before dependent work. Complete 6.1B and select on shared validation, then freeze settings and checkpoints in 6.3 before held-out scoring in 6.4. [M3 protocol](../milestones/03-Study-Design.md) · [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) |

## Acceptance evidence and M6 package

- [x] Link the formal contract, implementation checks and claim limits through the [M6 entry package](#m6-entry-package).
- [x] Run the bounded matched fit, donor audit and fresh-process restore. Record configuration, commands, data and checkpoint identities, resources and all attempts.
- [x] Give M6.1 the starting configurations, history requirements, prior exposure and measured costs. Carry the practical-usefulness threshold and any instructor requirement forward.
- [x] The project owner accepted bounded readiness in place of the older run matrix, with the recorded [control dispositions](#accepted-control-dispositions).

## Later work and current state

M6.1A may prepare baseline/search specifications, statistics and shared records independently while M5 proceeds. This issue's accepted package gates M6.1B integrated readiness and subsequent final comparisons; early preparation is not acceptance of incomplete models. See the [M6 split](../../Plan/Milestones/06-Controlled-Evaluation.md#four-issues-and-start-conditions).

M6 prepares optional learned baselines, fairly tunes all three classical baselines and learned comparisons, runs the accepted seed and population schedule, reviews the freeze and scores the held-out population. Final paired uncertainty belongs there. M7 consolidates analysis; M8 reproduces a frozen final main result and representative baseline on another machine.

**Outcome:** The project owner accepted the bounded M5 handoff. M6 remains planned. The M3 comparison and population decisions carry into 6.1B.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Apply the [5.1 numerical contract](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): two epochs; twelve ≤1h pilot fits, four ≤8h full fits, eight total full-validation selection candidates, 8h diagnostics and 12h repairs within 64h total. Enforce 8 GiB process-tree RAM / 6 GiB incremental disk, measure the initial reference cost before full execution, and revise prospectively if infeasible. The required complete 16-fit population/matrix is unchanged.

</details>

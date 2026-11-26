# 5.6 — Integrated pilots and M6 handoff

[Issue #36](https://github.com/Hsenabbass/ADTG/issues/36) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 26 November 2026. **Status:** CPU and Apple GPU pilots verified locally. The owner accepted the M5 handoff and closed #36 on 26 November 2026 after documentation review. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Measure local fit and scoring costs, verify checkpoint replay across devices, and count how often the proposed model finds a usable other-history swap. The results set the starting point for comparison budgeting. [Starting settings and limits](05-1-Design-and-Development-Contract.md#pilot-defaults-and-tunable-settings)

## Pilot method

The pilot used an 18 GB Apple M3 Pro on macOS 26.6.2, CPython 3.14.5 and PyTorch 2.9.1. From the full CERT preparation, fit one epoch on each of two complete-group training windows: 256 targets at offsets `[912664, 912920)` and 10,000 at `[912664, 922664)`. Warmup and the earlier training observations supplied the prefix. The fit and scoring workers used only warmup and training observations.

Use float32, four host threads, one inter-op thread, seed 42 and a cap of 16 attempts per swap. Run the CPU and GPU workers serially with the same initialization, CPU history index and sampler. The GPU worker runs tensors, forward and backward passes, and optimization on Apple's MPS backend with CPU fallback disabled. Save initial and final weights and the audit. In fresh scoring processes, verify hashes, restore the checkpoints, and score the same original rows with the earlier prefix rebuilt. Check exact scored IDs, initial weight digests and sampling outcomes. Use an absolute score tolerance of 0.00001 for finite-precision differences.

Training time sums sampling and optimizer time for one epoch. Whole-fit time adds loading, indexing and checkpoint I/O. Frozen scoring is measured separately. Peak process RAM includes history preparation. GPU driver allocation is a separate measure of the Mac's shared memory. Resource guards run at processing and artifact boundaries.

### Search review after 256 targets

At the approved cap, the CPU and GPU agreed on all outcomes. For session targets, 63 of 135 received a swap and eight lacked other history. For device targets, 6 of 121 received a swap and all had other history. The remaining 179 targets hit the cap, and every rejected candidate failed the occupancy or volume check.

To investigate the imbalance, the replay-only check took the first 12 capped misses per relation and repeated the search at a 256-candidate limit, with the same seed and epoch. It found replacements for five session targets and seven device targets. This selected set confirms that the cap misses some eligible replacements. Estimating the effect of a larger cap across CERT would require a representative sample. The 10,000-target pilot kept the cap at 16.

## Pilot results

| Targets | Fit device | Training time | Whole fit worker | Peak process RAM | Peak GPU driver allocation |
|---:|---|---:|---:|---:|---:|
| 256 | CPU | 0.09 s | 14.04 s | 3.02 GiB | — |
| 256 | Apple GPU | 0.89 s | 15.15 s | 3.14 GiB | 28.1 MB |
| 10,000 | CPU | 2.89 s | 18.74 s | 3.07 GiB | — |
| 10,000 | Apple GPU | 11.17 s | 25.56 s | 4.32 GiB | 38.0 MB |

At 10,000 targets, CPU spent 2.60 seconds on history and examples and 0.29 seconds on optimization. GPU spent 2.66 and 8.51 seconds, respectively. The optimization figures include tensor preparation. CPU was faster for both tested workloads on this Mac.

Both devices used all 10,000 targets in the ordinary exercise and made 39 optimizer updates. They found the same 4,241 eligible R swaps. The table divides accepted swaps by all targets of that relation in the measured window.

| Target relation | Targets | Successful swaps | Share | Other history empty | Hit attempt cap |
|---|---:|---:|---:|---:|---:|
| Session | 6,394 | 3,922 | 61.3% | 465 | 2,007 |
| Device | 3,606 | 319 | 8.8% | 0 | 3,287 |
| Total | 10,000 | 4,241 | 42.4% | 465 | 5,294 |

Fresh processes restored each checkpoint and scored the same original event IDs. Starting weight digests and the sampling outcome logs matched across devices at both sizes. The maximum score difference between the two independently fitted models was about 0.00000012 on 10,000 targets. Scoring took 1.70 seconds on CPU and 16.23 seconds on GPU, excluding setup. Reloading the same 256-target GPU checkpoint on CPU gave a maximum CPU-to-GPU difference of about 0.00000006. Both checks were within the declared tolerance.

The fit, scoring and lookup-review workers used 3 minutes 4 seconds of combined active time and about 0.71 MB of local artifacts. Peak process memory stayed below 8 GiB. The run added zero validation trials. The full preparation manifest SHA-256 was `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`. The run used the [pilot runner](../../tools/check_one_hop_pilot.py) at SHA-256 `381516dec02cde3f39143921e26a08aa41665ca2e97ba0e244b2a466c6d179e7`. The git-ignored local output root `local_outputs/issue56_one_hop_2026-11-25/` contains the per-device summaries, exact configuration and source hashes, score and checkpoint hashes, the search review and `summary.json`.

## Handoff to M6

| Handoff item | Accepted evidence and next check |
|---|---|
| Proposed model | Use the current CPU implementation with separate one-hop histories and one anomaly score. The fixtures check strict chronology, train-only vocabularies, the two loss terms and checkpoint replay. [Design](05-1-Design-and-Development-Contract.md) · [Integrated checks](05-5-Correctness-and-Dependency-Probes.md) |
| Cost and reproducibility | Use the measured CPU and GPU pilot costs to plan complete validation. Use the saved preparation, configuration and artifact hashes to reproduce the pilot. The owner deferred further optimization to 6.1 if the budget requires it, and to M7 for larger changes. [Runtime review](05-7-Runtime-Optimization.md#runtime-assessment) |
| Swap eligibility and controls | Recheck common eligibility and donor differences under M3. The matched R-off reference receives both genuine histories. The unequal coverage and end-to-end pairing result affect interpretation. [Swap audit](05-4-Cross-Relation-Objective-and-Controls.md) · [Pairing result](05-5-Correctness-and-Dependency-Probes.md#learning-results) |
| Prior development exposure | The mechanics pilot used training observations for fit and scoring. Enter the four exploratory fits and 15 checkpoint evaluations on the same enriched 1,000-event validation sample in the M6 ledger. [Run archive](../../verification/one_hop_mac_diagnostics.json) |

The accepted M5 scope covers the proposed implementation and bounded readiness. [6.1](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) owns the comparison matrix, control feasibility and resource budget. M6 also owns formal selection and the held-out freeze. Independent reproduction remains scheduled for M8.

## Reproduce the pilot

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

# 5.6 — Integrated pilots and M6 handoff

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Active. Gate F preflight is complete. The strict shuffled pilot is unavailable under the current settings, and larger runs await a separate decision.

**Updated:** 14 November 2026

**Contributors:** Codex (planning and preflight).

**Review:** The project owner accepted 5.5 and authorized the 5.6 preflight on 9 November. 5.6 acceptance is pending.

**GitHub:** [#36](https://github.com/Hsenabbass/ADTG/issues/36) — local evidence recorded here.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md)–[5.5](05-5-Correctness-and-Dependency-Probes.md).

The [Gate E design](05-1-Design-and-Development-Contract.md#gate-e-approved) and [Gate F preflight limits](05-1-Design-and-Development-Contract.md#gate-f-approved) govern this work. Read the timings and donor results first, then the cost estimates and M6 exit requirements.

## Goal and entry condition

Demonstrate complete model-family execution on existing data within known resources. Readiness is stronger than toy tests but is not final selection or held-out evidence.

Before expensive runs, verify the design/budget record, causal/sampler checks, reference/checkpoints and required controls. Reuse prepared data and actual manifest identity; preserve M4 artifacts and independent full/pilot preprocessing.

## Preflight and later run budget

- [x] Use the [8-hour Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved) to compare CPU and Mac GPU on the same chronological training blocks. Record time, memory, backend limitations and shuffle coverage. Keep it separate from the fixed pilot and full-validation candidate runs.
- [ ] Use those measurements to set the later run matrix, epoch schedule, seeds, checkpoint exposure, diagnostics and retry limits. Prioritize the full-input reference and proposed model, then the auxiliary controls. Keep the remaining comparison configurations in Gate E’s inventory.
- [ ] When budgeted, use the existing pilot and full-development splits and frozen replay. Pilot AP/AUROC remain null with reasons. Full runs score all validation targets and retain complete predictions, metrics, eligibility and cost records.
- [ ] Budget checkpoint replay and inference disruption separately from selection. Retain cumulative validation exposure, failures and repairs. Cross-machine reproduction remains M8.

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

**Proposed next decision.** Review the retrieval cost and strict-shuffle feasibility before authorizing larger runs. If proceeding with the current reference and proposed variants, start with a matched CPU pilot pair at seed 42, one epoch and one last-checkpoint evaluation per variant. Use the pilot to measure complete costs and stability of execution. Additional seeds are needed to measure variation. Set separate ceilings for full development, inference diagnostics and repairs after deciding on the pilot budget and the shuffle design. The preflight authorizes none of those runs.

## Proposed readiness scope after 5.7

Use [5.7](05-7-Runtime-Optimization.md) to establish optimized cost and equivalence before signing off readiness. Close out 5.6 with one matched reference/proposed mechanics pair on a declared small development population, frozen checkpoint restoration in a fresh process, and complete artifacts for that population. The 5.7 timing run can supply part of this evidence if its settings, population and artifacts match. Detection quality and seed stability for the selected configuration belong to M6.

Two comparison items need explicit dispositions. The strict shuffled control failed the pilot audit. Use a bounded training-only coverage check to see whether the required donors exist under the intended policy. If the strict control remains infeasible, decide whether to adopt a narrower matched control or narrow the alignment claim. A changed donor policy is a design decision. The two joint-encoder variants remain open in the Gate E comparison inventory and need a recorded implementation or scope decision. [Pilot audit](#pilot-donor-coverage) · [5.5 handoff](05-5-Correctness-and-Dependency-Probes.md#reproduction-and-handoff)

The small mechanics pair would replace the previous full-development and repeat-fit readiness requirements only after the revised exit criteria are adopted. Reduced validation or test populations also require a recorded M3 amendment before quality comparisons. The handoff should include the runnable model pair, measured costs, checkpoint reproduction, control decisions and cumulative development ledger. [M5 exit checklist](../../Plan/Milestones/05-Model-Development.md#done-before-m6)

## Acceptance evidence and M6 package

- [ ] Include the formal contract, core pseudocode, required derivations/correctness arguments, assumptions and claim status from 5.1–5.5. Demonstrate traceability to code/checks; retain limits and optional unproved questions without presenting them as guarantees. Required core gaps block dependent readiness claims.

- [ ] The issue deliverables and the [M5 exit checklist](../../Plan/Milestones/05-Model-Development.md#done-before-m6) have evidence. No unresolved core causality, matching, replay or full-scale feasibility defect remains.
- [ ] Required pilot/full readiness runs are complete. Partial/failed populations are not substitutes; poor detection can be accepted as a finding.
- [ ] Save design/runtime/configuration, source/code versions, preprocessing/data/manifest/checkpoint identities, seeds, commands and cumulative trials/checkpoints/failures. Keep data-bearing artifacts local.
- [ ] Deliver one runnable development recipe, all four adapters/configurations, inference diagnostics, checks and resource/eligibility instrumentation.
- [ ] Summarize actual findings/limits and record verification, human review and explicit milestone acceptance separately.
- [ ] Give M6.1 starting configurations, input/history restrictions, candidate search dimensions, prior trial/checkpoint history and measured resource estimates.
- [ ] Keep M3 usefulness/constraint-approval items visible before dependent decisions; do not define success after held-out outcomes or assume approval.

## Later work and current state

M6.1A may prepare baseline/search specifications, statistics and shared records independently while M5 proceeds. This issue's accepted package gates M6.1B integrated readiness and subsequent final comparisons; early preparation is not acceptance of incomplete models. See the [M6 split](../../Plan/Milestones/06-Controlled-Evaluation.md#four-issues-and-start-conditions).

M6 prepares optional learned baselines, fairly tunes all three classical baselines and learned comparisons, completes full-scale seed runs, reviews the freeze and scores real test. Final paired uncertainty belongs there. M7 consolidates analysis; M8 reproduces a frozen final main result and representative baseline on another machine.

**Current outcome:** preflight complete. Review retrieval cost and the shuffle design before deciding on a later run budget. Complete pilot and full-development readiness, fresh-process repetition on real development data and M5 acceptance remain open.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Apply the [5.1 numerical contract](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): two epochs; twelve ≤1h pilot fits, four ≤8h full fits, eight total full-validation selection candidates, 8h diagnostics and 12h repairs within 64h total. Enforce 8 GiB process-tree RAM / 6 GiB incremental disk, measure the initial reference cost before full execution, and revise prospectively if infeasible. The required complete 16-fit population/matrix is unchanged.

</details>

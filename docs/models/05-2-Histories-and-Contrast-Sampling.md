# 5.2 — Causal histories and contrast sampling

[Issue #32](https://github.com/Hsenabbass/ADTG/issues/32) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 25 November 2026. **Status:** Version 2 implemented and locally verified. Project owner accepted 5.2 on 25 November 2026, and issue #32 is closed. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Give the proposed model a compact view of the strictly earlier graph and prepare the two training exercises specified in [5.1](05-1-Design-and-Development-Contract.md). Read the input layout, then the sampling and verification sections. Training and score computation belong to 5.3.

## How an event becomes a model input

For Maya's device connection, the [one-hop builder](../../src/models/one_hop.py) reads the latest eight earlier edges in each of three groups for each relation: the exact pair, Maya on other computers, and other users on her computer. Two events at the same time always read the same earlier prefix. Each retained edge is an eight-field float32 row with its group, age and action. Three more scalars per group give occupancy, the logarithm of one plus the trailing count, and the logarithm of one plus the number of retained counterparts. The trailing count includes all events in the configured window, even if the model keeps only eight rows. Its lower endpoint is inclusive.

A relation block also provides the inclusive pair, user and computer elapsed values and their availability bits. For example, the most recent event for Maya is the later of the exact pair's last event and the user remainder's last event. The elapsed value is the logarithm of one plus the delay in hours and carries a true availability bit. Missing elapsed values are zero with a false bit. The current-event vector is clock, action, initial role and department, then the relation tag. Category vocabularies are fitted on the complete training partition and include distinct missing and unknown values. IDs support graph lookup and equality. The scorer reads feature rows, group scalars and elapsed fields. Raw prefix counts, latest timestamps, the original edge and donor pair remain audit metadata.

The direct S/T/C switches zero their field families before encoding and leave the field layout stable. The same switches govern which event alterations can be chosen. Retrieval still supplies scopes, occupancy and recency selection, consistent with 5.1's interpretation limits. `OneHopConfig` accepts either ordering of the two configured CERT relation names, with the current relation tag and blocks in that order. A third relation needs a separately approved data mapping and experiment.

## How the training examples are built

1. Build the genuine input for an observed target in the current training group.
2. Draw one enabled family per target and epoch. **S** draws a different previously observed computer. **T** draws an earlier observed training timestamp and requires both endpoints to have been seen strictly before that time. **C** flips to the other action in the same relation and shares the original history blocks.
3. Try distinct candidates in a sampled order. The default is eight attempts for S or T and one for C. Pick the first valid input that differs visibly. An exhausted family stays in the audit, with no fallback to another S/T/C exercise.
4. With a valid event alteration and a nonempty other history, look for one **R** swap. At the recipient's time, try up to 16 earlier observed alternative pairs from either relation. Match the three groups of the other history on availability and the 5.1 volume bins. A bin depends on all earlier events in the scope. For example, totals of 3 and 6 share a bin. Reject an equal visible replacement, then replace just the other relation block. A failed R search leaves the event exercise usable.
5. After preparing the complete group, the caller commits the original observed rows. Candidates have no commit operation.

`OneHopSampler.plan(event, epoch=...)` returns the genuine input, selected family, alteration and swap. Each attempt record distinguishes acceptance, empty support, exhaustion, cap hit, missing other history and event ineligibility. It records support size, actual attempts and rejection counts. The returned genuine and donor blocks carry count and recency metadata for coverage checks. `OneHopSampling` exposes the seed and retry limits. The deterministic seed derives from a version tag, the configured seed, epoch and canonical event index, with separate domains for choosing a family, sampling its candidates and drawing donors. Candidate draws use uniform sampling without replacement on the indexed support. Reproduction uses the recorded Python runtime and configuration.

## Correctness and cost

The original [replay and posting index](../../src/models/history.py) now exposes its shared strict-prefix machinery to both versions. The V2 path reads only the most recent ranks for each group. It does not initialize V1's older-record priorities or construct child trees. For a remainder group, the kept rank through a posting position is its endpoint prefix length minus the pair prefix length through that same position. It advances only on retained-group rows. A binary search therefore finds each requested rank without scanning a dense pair. Counts on the trailing interval use the same subtraction on the two interval counts. Given verified complete canonical partitions and that rank rule, every edge used at cutoff t is strictly earlier than t. The cursor advances only over an original timestamp group.

A uniformly shuffled finite candidate list gives every valid candidate the same chance of being the first accepted one, conditional on a success, because exchanging two valid candidates preserves the list's distribution. An attempt cap can still make success rare. The checks compare post-mask float32 feature rows, group scalars and elapsed fields before learned projection. For the averaging path, reduce the multiplicities of identical rows by their greatest common divisor. This leaves a canonical description of their proportions. For example, one of each of two rows gives the same mean as two of each in exact arithmetic. A floating-point reduction can have rounding differences. A distinct visible key does not guarantee a different learned score. In an R swap, the current input and original relation are shared unchanged, and the replay cursor is unchanged. These arguments apply to the specified representation and candidate supports, with predictive quality left open.

## Version 2 verification and handoff

The [Version 2 tests](../../tests/test_one_hop.py) compare retrieval with an independent prefix scan and M4's elapsed fields. They exercise tied timestamps, dense repeated pairs, a window boundary, reset, relation order, category masks, the three alteration families, strict endpoint discovery at shifted times, repeatability, cap exhaustion, and rejection of invisible donors. They verify that a successful swap changes only the other block. The full local test suite had 199 passes, including the existing Version 1 tests. Two tests requiring an Apple GPU were skipped because the test environment had no GPU access.

Run the focused checks from the repository root with the project's Python dependencies:

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop.py tests/test_history_and_contrasts.py
python3 tools/check_docs.py --self-test
```

A small label-free smoke check opened only the manifest-backed pilot warmup and training observations. It indexed 225,251 training rows, replayed 39,008 warmup rows and prepared examples for the first 256 training targets using seed 42 and epoch 0. The preparation manifest SHA-256 was `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`, verified again in 5.4.

| Exercise | Observed outcome on the 256 targets |
|---|---|
| Event alteration | 72 S, 90 T and 94 C chosen. All 256 yielded a valid candidate. |
| Other-history swap | 61 accepted, 60 skipped due to empty other history, and 135 reached the cap. |

This checks the loader, feature and sampler wiring. The sample is one early chronological block. The outcome does not establish donor coverage across CERT, runtime for training a model, or detection quality. Keep the matching rule and record coverage on the broader 5.6 pilot before drawing conclusions.

Use [the 5.1 contract](05-1-Design-and-Development-Contract.md) for defaults. The [5.3 trainer](05-3-Reference-Training-and-Checkpoints.md) constructs `OneHopReplay(warmup, train)` from complete prepared partitions, replays the allowed prefix, calls `OneHopSampler(replay).plan(event, epoch=...)` for each event in the current group, and then commits the genuine group. `OneHopReplay.build(event)` provides genuine inputs for frozen scoring. 5.4 checks the R objective on top of these inputs.

<details>
<summary>Version 1 — accepted historical implementation and evidence</summary>

The implementation, dates, results and acceptance below apply to the first version.

**Version 1 update:** 9 November 2026. **Historical status:** Implemented and locally verified. Accepted by the project owner. **Contributor:** Codex.

[Issue #32](https://github.com/Hsenabbass/ADTG/issues/32) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

## Goal and implementation

Give the model two independently replaceable histories, and generate training examples from earlier observations. The code follows [M3](../milestones/03-Study-Design.md) and [Gates C and E](05-1-Design-and-Development-Contract.md#gate-c-agreed).

| Component | How to use it |
|---|---|
| [Replay and retrieval](../../src/models/history.py) | Create `HistoryReplay(warmup, train)` from complete M4 loader frames. Add the matching validation frame for frozen validation replay. Read `next_group()`, process the group in any number of chunks, then call `commit()` once. `reset()` returns to the start. One index serves arbitrary earlier cutoffs. |
| [Model inputs](../../src/models/history_inputs.py) | `ModelInput.build(replay, event)` gives the current event and its own and other relation slots. `features(views)` exposes gated numeric fields and history trees before learned projections. Root, edge and summary fields have explicit scope, relation and availability metadata. |
| [Training and diagnostic plans](../../src/models/contrasts.py) | `ContrastSampler.event_plan(event, epoch=...)` returns the genuine input and one result per enabled S/T/C family. `controls(plan)` supplies the common auxiliary inputs and every shuffled training path, with explicit eligibility. `inference_disruption(event)` returns the genuine validation input and a candidate, so the caller can retain genuine input when replacement is unavailable. |

Replay uses the canonical event order and the existing train-only category codes. It rejects labels, mixed preparation identities, membership gaps and overlapping split boundaries. The pair, user remainder and computer remainder are disjoint within each relation. Each scope has prefix summaries independent of which records are retained. The inclusive M3 pair/user/computer summaries are available for parity checks. The graph features use Gate E’s disjoint scopes. Source time remains timezone unspecified.

The first hop keeps recent and older records under Gate C's quotas. Each historical record uses its own earlier cutoff for child retrieval and summaries. Record identity is shared across paths, while occurrence features preserve each path's scope and typed endpoint relationships. A donor replaces a complete relation slot, including its summaries, remapped identities and feature tree. The current event and untouched slot are reused. The only cache holds pure calendar transforms.

## Replay and sampling contract

```text
for each next genuine timestamp group:
    for each target in the group:
        read strict prefixes for the target and its historical anchors
        form the current input and requested event or donor plans
        keep acceptances, eligibility and failed search paths
    commit the original group
    optionally audit collisions in the now-committed observations
```

- **Prefix and isolation.** The input partitions must come from the same verified preparation. The index may contain later rows, but queries beyond the next uncommitted timestamp fail, and every posting and candidate support is sliced strictly before its own cutoff. By induction, the cursor exposes exactly the groups already committed. Committing advances over one group from the original input, and the sampler has no synthetic commit operation. Replacing one immutable slot leaves all other fields and the cursor intact.
- **Finite search.** Endpoint, time and donor supports are indexed by first observed availability. Each search uses a seeded random order without replacement, examines up to its cap, and returns the first candidate that satisfies that path’s rules. Under uniform ordering, exchanging any two valid candidates preserves the ordering law and swaps their first-acceptance outcomes. Their chances are therefore equal conditional on success for a fixed predicate. Donor B uses its own stream and rejects A’s pair and A-equivalent content within B’s cap. A cap hit leaves unexamined candidates unresolved. Older-record retention ranks stable hashes of event keys, separately from contrast randomness. Uniform-subset reasoning assumes independent uniform priorities before deterministic tie-breaking.
- **Eligibility and evidence.** Availability and volume bins use prefix counts. Visibility compares gated feature trees as multisets with multiplicity, using the same float32 values emitted for tensorization. Full STC checks both separated and joint views. `Coverage.record` aggregates eligible targets, support, attempts, rejection reasons, observed and retained history, and original/replacement volumes by relation and path. The optional post-commit collision audit includes genuine equal-time matches without using them to accept or reject contrasts. Any unavailable required nonempty path makes the full shuffled plan unavailable.

`HistoryConfig` and `SamplerConfig` carry the approved starting settings. The implementation uses seed 0 for retention and 42 for contrasts unless configured otherwise. Keep the resolved settings and preparation identity with run records. Posting searches bound prefix and window queries. Ranking older records still scans the eligible older range, and the retained-record caps alone give no throughput or memory guarantee.

## Verification and handoff

The [5.2 tests](../../tests/test_history_and_contrasts.py) compare indexed queries and two-hop selections with a direct scan, and check parity with M4's elapsed values, masks and rolling counts. Fixtures cover same-time groups, earlier cutoff reconstruction, older records beyond rolling windows, empty and retained-empty scopes, typed remapping, joint visibility, reproducible capped searches, post-commit collisions and a failed altered-endpoint shuffle path.

An independent scan checks the full computer, timestamp and donor-pair proposal lists against the original fixture rows. A fixed proposal order verifies that a time shift rejects endpoints first seen at its cutoff. A hand-enumerated donor fixture checks same-bin matching at different counts, rejection of identical remapped inputs, and ineligibility when a valid donor falls beyond the attempt cap.

The full local suite passed all 130 tests, including 14 for 5.2. The documentation checker passed. Run the same checks from the repository root with the existing requirements environment.

```sh
python -B -m pytest -q -p no:cacheprovider
python3 tools/check_docs.py --self-test
```

A local smoke check loaded the manifest-backed pilot observations, indexed 225,251 training rows, replayed 39,008 warmup events and constructed event and control plans for the first complete training group (one target). This establishes loader compatibility. Real donor coverage and resource limits remain for Gate F.

5.3 receives replay, pre-projection inputs and event plans. 5.4 receives donor replacements, common eligibility and shuffled-path outcomes. 5.5 can reuse the scan oracle and coverage counters. Neural training, checkpoint replay, model-level intervention checks and preflight measurements remain downstream.

The earlier November 7 settings remain available in the [historical issue record](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-2-Histories-and-Contrast-Sampling.md).

</details>

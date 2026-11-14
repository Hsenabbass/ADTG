# 5.2 — Causal histories and contrast sampling

**Updated:** 9 November 2026. **Status:** Implemented and locally verified. Accepted by the project owner. **Contributor:** Codex.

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

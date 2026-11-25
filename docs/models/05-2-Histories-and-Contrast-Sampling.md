# 5.2 — Causal histories and contrast sampling

[Issue #32](https://github.com/Hsenabbass/ADTG/issues/32) · [Milestone report](../milestones/05-Model-Development.md) · [Design](05-1-Design-and-Development-Contract.md)

**Updated:** 26 November 2026. **Status:** Implemented and locally verified. The project owner accepted 5.2 and closed #32 on 25 November 2026. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Turn canonical event groups into model inputs and label-free training examples. The replay determines what can be read, the sampler determines which input changes, and 5.3 consumes the resulting plan.

## Read the earlier graph

The [replay and posting index](../../src/models/history.py) indexes canonical observed rows. A query for user $u$, computer $v$ and cutoff $t$ filters each relation to timestamps strictly before $t$. Its three scopes are the exact pair $(u,v)$, the user minus that pair, and the computer minus that pair. Query the latest eight rows per scope by default. At a shared timestamp, stage every target against the same earlier prefix and commit the complete genuine group after its reads.

| Output | Fields |
|---|---|
| Retained edge row | Eight float32 fields for scope, scaled age and action. |
| Group summary inputs | Occupancy, scaled count over the trailing interval, and scaled count of retained counterparts. The trailing count includes rows beyond the retention limit. |
| Relation-level elapsed features | Pair, user and computer elapsed values in scaled hours, each with an availability bit. The inclusive user elapsed comes from the later of the last pair event and the last user-remainder event. |
| Current-event vector | Source-clock features, action, initial role and department, then the relation tag. Training-partition vocabularies distinguish missing from unknown values. |

For example, a query at 09:07 includes a 09:00 pair event and excludes a 09:07 event. A count window of length $W$ uses the half-open interval $`[t-W,t)»$. An unavailable elapsed value is zero with a false bit. Section 5.1 defines the transforms. Raw counts over the full prefix, latest timestamps and the donor pair are audit fields.

`OneHopConfig` accepts either ordering of the two CERT relations and a nonempty subset of S/T/C in canonical order. The direct switches zero their fields and remove their alteration families. Scope, occupancy and recent-edge selection remain part of graph retrieval. [Input builder](../../src/models/one_hop.py)

## Construct training examples

| Family | Support | Acceptance |
|---|---|---|
| S | Different computers observed strictly earlier in warmup or training | Rebuild both histories and keep a visibly different input. |
| T | Distinct earlier timestamps with an observed training event | Both endpoints must be known strictly before the candidate time. Rebuild all fields that depend on time and keep a visible change. |
| C | The other allowed action in the target relation | Change the current-event vector and reuse both histories. |
| R | Different pairs first observed earlier in either relation | At the recipient cutoff, match the other block on each group's occupancy and full-prefix volume bin. Replace only that block if the change is visible. |

Here a *visible change* means a change to the data provided to the scorer before learned projection. Compare fixed fields exactly. For pooled edge rows, divide identical-row multiplicities by their greatest common divisor and compare the reduced counts. One copy each of two rows and two copies each produce the same mean in exact arithmetic. Floating-point reductions can still round differently. Distinct visible keys can also map to the same learned score.

```text
For each genuine target in the complete timestamp group:
    Build the genuine input. Draw one enabled S/T/C family uniformly.
    Draw and order up to eight distinct candidates for S or T, or use C's sole candidate.
    Keep the first valid, visibly different alteration. Record failures in that family.
    If the alteration succeeds and the other history is populated:
        Draw and order up to 16 distinct donor pairs at the target cutoff.
        Check occupancy and volume before building each full candidate.
        Keep the first valid, visibly different replacement for the other block.
    Return the genuine input, family, accepted examples and attempt records.
After all reads, commit the observed group.
```

A failed event alteration gives no event or R pair for that target in that epoch. A failed R search leaves an otherwise usable event pair intact. The sampler records acceptance, empty support, exhaustion, cap hit, missing other history and event ineligibility, with support sizes, attempts and rejection counts.

`OneHopSampler.plan(event, epoch=...)` uses separate keyed streams for family choice, event candidates and donors. The stable 128-bit BLAKE2b digest covers the sampler domain, configured seed, epoch, canonical event index, stream and optional family or relation slot. It seeds Python's local random generator. Candidate lists are sampled uniformly without replacement over the indexed support. Reproduce the exact draws with the saved configuration and Python runtime. [Seed encoding](../../src/models/history.py) · [Sampler](../../src/models/one_hop.py)

## Correctness and limits

| Claim | Argument and check |
|---|---|
| **5.2-C1 · Strict prefix** | With complete canonical partitions, every query uses a strict upper timestamp bound and the cursor advances over complete genuine groups. The scan oracle checks ties, reset, later-row perturbations and window endpoints. |
| **5.2-C2 · Exact remainder ranks** | Through an endpoint posting position, subtract the pair prefix length from the endpoint prefix length. The difference increases by one exactly at rows in the remainder. Binary search finds the first position at each requested rank. Subtract the interval counts analogously. The oracle checks dense pairs without relying on the index. |
| **5.2-C3 · First valid candidate** | For a fixed support and deterministic acceptance rule, exchange any two valid candidates in a uniformly sampled ordered list. This preserves the law and exchanges their first-acceptance outcomes. Conditional on success, all valid candidates therefore have equal selection probability. A small cap can yield low overall acceptance. |
| **5.2-C4 · Swap isolation** | The replacement contains one new relation block, with the current input and own block unchanged. The plan leaves the observed cursor unchanged. Tests check the untouched inputs and reject identical donors. |

## Verification and handoff

The focused tests cover an independent prefix scan, agreement with M4 elapsed fields, dense repeats, masks, relation order, all three alteration families, endpoint discovery after shifting time, and search failures. The full suite at 5.2 had 199 passes and two skips in an environment without Apple GPU access.

A label-free smoke check indexed 225,251 training rows, replayed 39,008 warmup rows, and prepared the first 256 pilot training targets at seed 42, epoch 0. The preparation manifest SHA-256 was `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`.

| Exercise | Outcome on 256 targets |
|---|---|
| Event alteration | 72 S, 90 T and 94 C draws. All 256 yielded a valid alteration. |
| Other-history swap | 61 accepted, 60 skipped for empty other history, 135 reached the cap. |

This smoke check verifies loader and sampler integration on one early block. 5.6 measures coverage and cost in a larger window. The [trainer](05-3-Reference-Training-and-Checkpoints.md) calls the sampler for each observed group and uses `OneHopReplay.build(event)` for genuine-only frozen scoring.

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop.py tests/test_history_and_contrasts.py
```

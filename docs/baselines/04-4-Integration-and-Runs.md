# 04.4 — Integrated development runs

**Updated:** 7 November 2026 | **Status:** Implementation verified; full runs and teammate reproduction pending.

## Scope and entry point

Use `python -m src.eval.experiments --prepared-root "<prepared directory>" --output-root "<new runs directory>"` with the environment from `requirements.txt`. Original CSVs stay in the dataset folder. Store outputs in `prepared_m4_41_v2/runs/m4_v1/` so generated files remain grouped. Existing run roots are never overwritten.

The entry point loads only warmup, training and validation. It runs the fixed pilot first, then full validation, then repeats full EdgeBank in a fresh process. It never scores the real held-out test. The pilot has no positives and is for correctness/resources; AP/AUROC must remain undefined.

## Fixed plan before results

There is **one configuration per method and no parameter search**. Trial budget: one configuration, with the same 7,200-second cap per run; stochastic repetitions are not extra tuning trials. EdgeBank uses one seed because it is deterministic; MIDAS-R sketches and Isolation Forest use seeds 42, 43, 44. Pilot mechanics runs use seed 42. Batch size is 500 and Isolation Forest uses one job.

| Method | Settings |
|---|---|
| EdgeBank | Infinite memory, directed endpoint pair, binary unseen-pair score. |
| MIDAS-R | 2 sketch rows, 2,719 buckets, 60-second ticks, decay 0.5; documented causal adaptation. |
| Isolation Forest | 150 trees, `max_samples=auto`, `contamination=auto`, one-hot encoding, zero missing-elapsed imputation plus masks, 1h/24h causal counts. |

These are declared M4 development baselines, not claims of optimal settings. M5/M6 must preserve split/input rules and match/disclose tuning budgets before comparisons; any new search needs a new recorded budget and validation-only selection. Shared data-preparation cost, loading, fitting, replay, inference, checkpoint writing and evaluation are recorded separately.

## Integration checks and failure behavior

- All replay partitions are checked before fitting: nonempty correct split, increasing complete identities beginning at zero, strict timestamp separation and adjacency across parts. Manifest-backed runs additionally check the actual manifest SHA-256, full/pilot namespace, counts, membership digests and time bounds. Annotations must carry the same preparation identity. Loader frames retain that identity in `attrs`; bare low-level synthetic frames can still be used for tests, but are labelled `manifest_verified=False` and are not production evidence.
- Validation replay is warmup + training. Test replay is supported only for restored checkpoints with `fit_detector=False` and an explicit validation prefix. The real experiment entry point exposes no test option; the final lifecycle is tested on artificial fixtures only.
- Runtime fitting/replay/scoring failures preserve all target rows. Earlier successful chunks remain; unknown/failed targets have null scores and reasons. Summaries mark failed runs invalid and leave primary metrics undefined. Invalid input fails preflight before fitting; callers must correct it rather than retrying a partially updated detector. Timeouts preserve invalid target artifacts too. A failed worker stops the experiment plan.
- Successful runs save predictions, evaluation/provenance, a reset fitted-model checkpoint and checksums. Summaries aggregate seeds without averaging scores. The fresh-process repeat checks prediction equality; it does not replace independent teammate reproduction.

## Isolation Forest execution

The frozen forest now scores a computational batch once after causal features have been constructed timestamp group by timestamp group. Its tree predictions read only those features, not the subsequently updated history. Replay commits timestamp arrays directly. Fitting may reuse 4.1's checked training features; scoring computes elapsed times, masks and counts from live replay history, so scoring timing includes causal feature work. Dynamic/cached fitting, reset/replay and batch-size checks protect equivalence. No model information, score definition or split is changed by these execution improvements.

## Evidence and completion

Integration regressions cover future/equal/overlapping/missing replay, mixed namespaces, real manifest propagation, fit/replay/scoring/nonfinite failures, timeout artifacts and restored-checkpoint test replay on fixtures. Initial full suite: **115 passed**. Full-data results will be recorded here after the fixed plan completes.

Pending: successful pilot/full runs, saved-result verification, and independent teammate reproduction/review. M4 is not complete until those requirements and pending earlier reviews are satisfied. No issue or milestone is closed by implementation checks alone.

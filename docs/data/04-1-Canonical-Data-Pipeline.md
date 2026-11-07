# 04.1 — Canonical data pipeline, scoped feature engineering, and split manifests

**Team overview:** [Main M4 report](../milestones/04-Pipeline-and-Baselines.md). This file retains the detailed issue evidence.

**Issue:** #27 — [Canonical Data Pipeline](https://github.com/Hsenabbass/ADTG/issues/27)

**Milestone:** 04 — Shared pipeline and baselines

**Owner:** @akrabih (original delivery); Codex (repairs/revalidation) | **Reviewer:** Project teammates, approval reported by project owner

**Status:** Complete — repaired pipeline verified on full local inputs; teammate approval reported

**Updated:** 7 November 2026

**Current review (7 November 2026):** Sections 1–10 and the original verification JSON describe the earlier delivery. [Section 11](#11--repair-record-7-november-2026) records the current 4.1 repairs separately. Full-data revalidation passed and teammate approval was reported by the project owner on 7 November 2026. Detector guards belong to 4.2; metric/resource fixes to 4.3; complete runner/provenance/reproduction to 4.4.

## 1. Purpose and scope

Implement the canonical CERT r5.2 preparation required by [03.1](../protocol/03-1-Task-and-Splits.md), [03.2](../protocol/03-2-Evaluation-and-Comparisons.md), and [03.3](../protocol/03-3-Interface-Spec.md). The pipeline prepares every observed session/device action, physically separate evaluator annotations, causal features, full and pilot splits, train-only preprocessing records, and a versioned manifest.

The source implementation in `src/data/` imports neither `src.models` nor `src.eval`. Output tables conform to their shared interface. No baseline/evaluator source is replaced. Neural modeling, auxiliary negative sampling, checkpoint selection, and full experiment orchestration remain work for later issues.

## 2. Supplied inputs and verification

The supplied `cert_r5.2_subset.zip.rar` is a RAR v5 archive. After external extraction, its `needed for now` folder contains:

- `logon.csv`: 1,810,070 events.
- `device.csv`: 836,984 events.
- `LDAP/2009-12.csv`: initial organizational context.
- `answers/insiders.csv` and 99 r5.2 incident CSVs under the four scenario folders.

The selected collection contains **2,647,054 events**, **2,000 users**, **2,004 computers**, and **3,300 distinct incident-associated observations covering 97 of 99 incidents**. These counts were checked against the supplied files. Both selected raw streams have zero duplicate IDs and zero exact duplicate records. Duplicate `(relation_id, raw_id)` keys fail preparation rather than being silently dropped. Equal payloads with distinct legitimate IDs remain separate observations.

Required fields, exact activity headers, timestamps, relation/action values, LDAP uniqueness, and many-to-one user joins are validated. Every event user joined to December 2009 LDAP. The original 30 empty department rows remain explicitly missing; no future directory snapshots are loaded.

Selected answer records join on **log type + raw ID**, followed by exact timestamp/user/computer verification. All 3,300 selected answer events matched; no metadata mismatches occurred. An incident ID is the original incident filename stem; its scenario ID derives from the source index and filename. Multiple memberships are retained as lists without duplicating event rows. The 99 incident files are cross-checked against the r5.2 entries in `insiders.csv`.

These are incident observations, including preparation; unmatched background is not independently verified benign activity. Labels never choose splits, pilot dates, entities, features, vocabulary, or preprocessing statistics. The pipeline constructs all those objects before opening the answer files. Aggregate label counts are subsequently written as preparation evidence, as required by Issue 4.1; they are not a basis for shifting boundaries.

## 3. Implementation files

| File | Responsibility |
|---|---|
| `src/data/schema.py` | Independent canonical schema, elapsed/mask names, category sentinels, observed-table validation. |
| `src/data/features.py` | Timestamp-group feature pass, rolling counts, train-only context encoding and optional frozen transforms. |
| `src/data/pipeline.py` | Raw ingestion, entity joins, ordering, full/pilot splits, annotation joins, Parquet output, manifest, atomic publication, readback checks, CLI. |
| `src/data/loaders.py` | Checksum-validated development/evaluator loading and explicit held-out test gate. |
| `tests/test_data_pipeline.py` | Raw-format fixture, independent feature oracle, negative tests, split/preprocessing checks, roundtrip/manifest checks, existing-adapter integration. |

### Entity and context mappings

User and computer IDs occupy separate contiguous integer namespaces. First occurrence in the canonical chronology determines each ID, so changing a future entity cannot renumber earlier entities. Mappings identify entities; no spelling or numeric magnitude is supplied as a predictive feature. A complete mapping file is not evidence that later node activity is available.

Role and department vocabularies are fitted only on the applicable training targets. Normal categories use nonnegative contiguous IDs, `-1` means a missing source value, and `-2` means a nonmissing category absent from training. Full and pilot preparations fit independently. Never mix their encoded context or preprocessing records.

`raw_id`, `event_idx`, and `split` remain administrative columns for joining and replay; downstream detectors must keep them out of predictive feature matrices. `file_tree` stays in the original local source CSV and never enters model-facing outputs. There are no physical USB nodes.

## 4. Ordering and historical features

Sort by `(timestamp, relation_id, action_id, raw_id)` with ascending Unicode-code-point string ordering for raw IDs. Assign `event_idx = 0 .. N-1`. Relation/action codes exactly follow 03.3:

| Relation | ID | Actions |
|---|---:|---|
| SESSION_EVENT | 0 | Logon = 0; Logoff = 1 |
| DEVICE_EVENT | 1 | Connect = 2; Disconnect = 3 |

Source timestamps remain timezone-naive `datetime64[ns]`. No timezone is invented, and no conversion to UTC is performed. Calendar grouping of these naive timestamps in the existing evaluator preserves the recorded date.

A single chronological state pass computes six nullable `float64` elapsed features and six boolean availability masks: user, computer, and user/computer pair, separately for session and device history. The pass reads **all** members of a timestamp group against prior timestamps before committing any member. First occurrences have null elapsed values and false masks. Available elapsed values are strictly positive.

The same pass also computes raw integer rolling counts for those six scopes over **3,600-second and 86,400-second** windows. Windows are `[t-W, t)`: the left endpoint is included and simultaneous events are excluded. Deques discard expired observations with amortized linear work for a fixed number of windows. No slow rowwise Pandas `groupby().diff()` is used to implement the causal features.

The feature pass uses only observed history. Incident-associated events remain in that history. Missing action partners are retained rather than imputed as known session or USB lifecycles. These features are historical diagnostics, not a four-component anomaly explanation.

### Train-only preprocessing

Events keep elapsed times in seconds and counts in raw units. `preprocessing/full_train.json` and `preprocessing/pilot_train.json` store their respective category vocabularies, fitting event ranges/counts, zero-imputation convention, diagnostic elapsed medians, and `log1p` population-standardization means/scales. Availability masks remain separate. Scales of constant features are 1.

The optional frozen transform is `log1p -> zero imputation -> population standardization`, with all statistics fitted on training targets only. Warmup supplies historical state but is excluded from fitting. The pipeline does not apply these scalers to the canonical event tables, so existing Isolation Forest can continue fitting its own encoders/scalers without double transformation. Its default 1h/24h count and elapsed definitions match the preparation.

## 5. Full chronological splits: measured results

Warmup is fixed to `[2010-01-02 00:00:00, 2010-01-09 00:00:00)`. After warmup, use cumulative positions `ceil(0.70N)` and `ceil(0.85N)`, advancing each to the end of its timestamp group. The source-calendar boundaries were computed without labels.

| Partition | Events | Session / device events | Incident observations | Represented incidents |
|---|---:|---:|---:|---:|
| Warmup | 39,008 | 26,723 / 12,285 | 0 | 0 |
| Train | 1,825,644 | 1,247,783 / 577,861 | 2,016 | 53 |
| Validation | 391,196 | 268,332 / 122,864 | 814 | 40 |
| Test | 391,206 | 267,232 / 123,974 | 470 | 26 |
| Total | 2,647,054 | 1,810,070 / 836,984 | 3,300 | 97 distinct overall |

Incident counts can overlap across partitions and must not be summed as independent incidents.

| Partition | First observed timestamp | Last observed timestamp |
|---|---|---|
| Warmup | 2010-01-02 02:24:51 | 2010-01-08 23:56:58 |
| Train | 2010-01-09 00:00:03 | 2010-12-21 07:33:00 |
| Validation | 2010-12-21 07:33:24 | 2011-03-11 11:02:33 |
| Test | 2011-03-11 11:02:40 | 2011-06-02 06:38:55 |

The manifest records inclusive last timestamps and exact event membership digests, rather than treating unobserved gaps as events. No timestamp group crosses a boundary.

## 6. Two-month pilot

Resolve 03.1's two-month interval deterministically as **two calendar months beginning at the warmup end**: `[2010-01-09 00:00:00, 2010-03-09 00:00:00)`, using `DateOffset(months=2)`. This makes the formerly unspecified endpoint executable; it is recorded in the manifest and was fixed before inspecting pilot annotations. The entire target interval fits within global training. Use the original seven-day warmup and a 70/30 target split, advancing its boundary to the end of the timestamp group.

| Pilot partition | Events | Session / device events | Incident observations |
|---|---:|---:|---:|
| Warmup | 39,008 | 26,723 / 12,285 | 0 |
| Train | 225,251 | 154,220 / 71,031 | 0 |
| Validation | 96,521 | 66,454 / 30,067 | 0 |

Pilot training ends at `2010-02-18 16:15:00`; pilot validation starts at `2010-02-18 16:15:09` and ends at `2010-03-08 23:56:37`. The retained pilot interval includes all 2,000 active users and all 2,004 active computers; pilot validation itself contains 1,993 users and 1,997 computers. These are measured counts, not assumptions from full-dataset totals.

**The pilot contains no answer-key matches.** Its validation AP and AUROC are undefined under the project convention. Use a predeclared fixed training schedule for correctness/resource checks; no AP-based selection, favorable label-based slice search, or detection claim is justified. Full validation has both classes and may support the later selection protocol. Pilot event IDs retain their original global identity; the full and pilot manifests define distinct partition/preprocessing namespaces.

## 7. Local artifacts and access

The output root is a new local directory, e.g. `local_data/cert_r52_v1`. Required products are:

```text
manifests/split_manifest_v1.json
mappings/user_mapping.parquet
mappings/pc_mapping.parquet
preprocessing/full_train.json
preprocessing/pilot_train.json
development/full/events/{warmup,train,val}.parquet
development/full/annotations/{warmup,train,val}.parquet
development/pilot/events/{warmup,train,val}.parquet
development/pilot/annotations/{warmup,train,val}.parquet
holdout/full/events/test.parquet
holdout/full/annotations/test.parquet
```

Every observed-event Parquet contains the ten canonical columns plus causal elapsed features, masks and raw count features. It contains no annotation columns, original user/computer strings, or `file_tree`. Every annotation Parquet contains only `event_idx`, `label`, `incident_ids`, and `scenario_ids`. Annotation lists are explicitly Arrow `list<string>`, including all-background partitions.

`load_development` opens only warmup/train/validation **event** files. Annotations require a separate evaluator call. Test event/annotation access requires `allow_test=True`; the pilot has no test split. This is protection against accidental development access, not filesystem security or proof that nobody has previously seen aggregate test information.

The manifest records input SHA-256 checksums/sizes, source/code/environment versions, source/label audit results, fixed split rules, actual counts and time ranges, per-relation counts, incident/scenario mapping and overlaps, event-membership digests, artifact checksums, and independent preprocessing paths. Runtime membership is stored in the Parquet `event_idx` column and checked against the manifest digest.

Preparation writes into a temporary sibling directory, reopens and validates all outputs, then publishes the final directory. Existing outputs cause an error. Failed preparation removes only its temporary directory. Loaders verify artifact checksums. Integrity verification is allowed to inspect held-out artifacts during preparation, without using their behavior or labels for model/feature selection.

Raw data, prepared Parquets, mappings and data-bearing manifests remain local under Milestone 02's recorded scope. The downloadable code bundle contains aggregate verification results only. Retain the dataset attribution and both licensing notices recorded in Milestone 02; the supplied subset does not itself contain the older `license.txt`.

## 8. Verification performed

- Full supplied-data preparation completed with expected official counts enforced.
- All generated event and annotation Parquets were reopened; dtypes, exact identity alignment, label counts, disjoint/complete partition membership, strict boundary separation and checksums were validated.
- The 15 new Issue 4.1 tests passed, including parameterized malformed-input cases and optional existing-baseline integration.
- All 18 existing baseline causality tests passed. The new tests also exercise all three existing classical adapters.
- The final combined source/test suite completed with **40 passed** in 35 seconds. Earlier executions intermittently failed the unchanged 4.3 resource-tracker integration test because it recorded `peak_ram_mb = 0.0`; the final run passed without modifying that source. Treat this as a resource-measurement portability concern, not a detection or data-preparation result.
- An independent direct-history oracle checked sampled real development rows across all six scopes and both rolling windows. This verifies feature definitions separately from the implementation's state pass.

See `verification/issue41_verification.json` for machine-readable measured counts, versions, checksums and verification outcomes. Preparation and small-fixture adapter checks do not establish baseline detection performance, neural-model correctness, or deployment guarantees.

## 9. Integration decisions and remaining M4 work

This implementation follows the revised 03.1–03.3 protocol: unlabeled potentially contaminated training traffic, scalar downstream scores, strict timestamp-group causality, train-only fitting, source-calendar time, and evaluator-only incident labels. It introduces no learned cross-relation objective or four-component score requirement.

Existing 4.2 integration:

- The canonical schema and elapsed/mask names match `src.models.base`.
- Existing detectors may receive the model-facing tables directly.
- Isolation Forest may use the supplied elapsed columns, but they must remain paired with the matching replay prefix. The raw-format tests independently verify precomputed/dynamic agreement on the fixture.
- Inference requires complete timestamp groups and monotonically advancing calls. The prepared split boundaries and loader ordering ensure this; the existing base class alone is not a guard against every incorrect caller sequence.

Existing integration concerns, assigned by the current M4 plan:

1. **Daily tie policy (4.3):** 03.2/03.3 specify deterministic `(-score, event_idx)` top-K as primary. Existing 4.3 uses hypergeometric expected metrics as primary and deterministic results as secondary. Correct the implementation to follow M3; expected-tie metrics remain separately labeled supporting checks. Bootstrap triage must use the same deterministic primary selections.
2. **Incident versus scenario identity (4.3/4.4):** 4.3 verifies separate incident/scenario metrics; 4.4 supplies both annotation columns. Use `incident_recall_at_k` with original `incident_ids`, not scenario templates.
3. **Manifest propagation (4.4):** pass the generated manifest identity/checksum through production evaluation. The existing convenience runner does not currently expose that argument; its fallback hash is not the full 4.1 split manifest.
4. **Resource provenance (4.3):** investigate the intermittent zero-RAM reading before claiming reliable resource benchmarks, even though the final suite passed. RSS and Python-allocation measurements are different quantities.
5. **Final replay (4.4 fixtures; M6 real test):** restore the selected model with frozen preprocessing, then replay warmup + training + validation before test. No refitting on validation is part of the protocol. M4 verifies this path using artificial fixtures only.

These are disclosed integration tasks in existing components, not unrecorded changes to their implementations or evidence that the new data preparation is a complete experiment runner.

## 10. Completion checklist

- [x] Ingest and validate selected raw sources and fixed LDAP context.
- [x] Produce contiguous entity mappings and audit identities/duplicates.
- [x] Deterministically order all events and assign global event indices.
- [x] Compute six strictly causal elapsed features/masks with timestamp-group independence.
- [x] Create chronological full splits and reserve test files.
- [x] Create the contiguous two-month pilot with independent training-fitted preprocessing.
- [x] Physically separate observed events and evaluator annotations.
- [x] Generate the versioned split manifest and verify readback/membership.
- [x] Add automated tests for ordering, first-event masks, train-only fitting, annotation separation and adapter compatibility.
- [x] Team review and sign-off — approval reported by project owner on 7 November 2026; individual reviewer names not supplied.

Run and installation instructions: [START_HERE.md](../../START_HERE.md) at the repository root. The root-relative path from this document is `../../START_HERE.md`.

## 11 — Repair record: 7 November 2026

This repair builds on the original delivery above. It changes 4.1 only, not the M3 rules or the detector/evaluator logic owned by 4.2–4.4.

- Loaders and preparation readback now share partition validation. They require the canonical path for the requested full/pilot split before opening a Parquet, then check its checksum, schema, row count and ordered membership digest. Event split values and time boundaries must match the manifest. Wrong paths cannot silently load training or test records as validation.
- Annotation validation checks identity/label types, unique keys, binary labels, list memberships and the incident-to-scenario mapping. Labels and incident memberships must agree; annotations must match the manifest's positive count and membership.
- Observed-event validation requires all declared elapsed/mask/count columns. Counts must be nonmissing nonnegative integers. Count windows are now recorded per dataset variant; older default-window manifests remain readable with the existing defaults.
- New manifests identify the agreed protocol as `03-Main-2026-11-04`. Existing preparation evidence is retained, not relabelled as a new run.
- Git now ignores root `/data/` rather than every folder named `data`, allowing new `src/data/` code and `docs/data/` reports to be tracked. Local data, Parquets and experiment outputs remain excluded.
- `requirements.txt` includes `requirements-issue41.txt` as the common data dependency set and adds baseline/evaluator dependencies. The run guides describe a virtual environment and external input directories.

Tests add rejection of wrong dataset/split paths before file reads, content errors with matching checksums, custom-window roundtrip, exact full/pilot boundaries and left-inclusive windows with simultaneous-event exclusion.

**Verification:** `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` completed with **61 passed** (36 data tests and 25 existing baseline/evaluator tests). Environment: Python 3.14.5, NumPy 2.5.4, pandas 3.1.0, PyArrow 26.0.0 and scikit-learn 1.9.1. `python -m pip check` found no broken requirements; the preparation CLI help and changed documentation links also passed checks. Existing pandas deprecation warnings originate in the unchanged 4.2 Isolation Forest code. Git ignore checks confirmed new data-package source/reports are trackable while local Parquets/raw data remain ignored.

**Clean setup:** created a separate temporary virtual environment and installed `requirements.txt` from scratch. The data suite completed with **36 passed**, including the adapter integration test, and `pip check` passed. Resolved versions: Python 3.14.5, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, SciPy 1.18.1, psutil 7.2.2 and pytest 9.2.0. This checks one fresh installation; it does not claim every allowed package combination or operating system was tested.

**Full-data acceptance (7 November 2026):** Repeated the repaired pipeline against `/Users/hsen/Desktop/CERT r5.2/` with official counts enforced. All input/annotation checks and full/pilot Parquet readback passed. The results match the earlier counts: 2,647,054 events and 3,300 distinct incident observations; full warmup/train/validation/test counts 39,008 / 1,825,644 / 391,196 / 391,206. Pilot train/validation counts remain 225,251 / 96,521 with no positives. Source checksums still match all 103 manifest inputs. A separate direct-history calculation passed 162 elapsed/count checks across nine sampled development events and all six scopes; development event/annotation alignment and default test-access rejection also passed. See [aggregate revalidation evidence](../../verification/issue41_revalidation_2026-11-07.json).

Original inputs remain in their folder, unchanged. Generated artifacts are grouped in its single `prepared_m4_41_v2/` subfolder, containing only `manifests/`, `mappings/`, `preprocessing/`, `development/` and `holdout/`. The manifest and data-bearing outputs stay local. Reproduce with:

```sh
python -m src.data.pipeline --input-root "/Users/hsen/Desktop/CERT r5.2" --output-root "/Users/hsen/Desktop/CERT r5.2/prepared_m4_41_v2"
```

That output now exists; verify it with `verify_prepared` rather than overwriting it. Use a new output directory only for a deliberate new preparation. Teammate approval was reported by the project owner in chat; no individual names or independent reproduction by a named reviewer are claimed. Issue 4.1 is accepted. M4 is complete under the scope recorded in its main report and plan; cross-machine reproduction belongs to M8. Held-out files were checked for preparation/integrity only: no real held-out detection evaluation or new baseline experiment was performed by this 4.1 revalidation.

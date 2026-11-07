# 4.1 — Prepare canonical events, features and split manifests

[Main M4 report](../milestones/04-Pipeline-and-Baselines.md) · [Issue #27](https://github.com/Hsenabbass/ADTG/issues/27)

**Status:** Complete: repaired pipeline/full local inputs verified; teammate approval reported by project owner, 7 November 2026. **Contributors:** @akrabih (original), Codex (repairs/revalidation). Individual teammate reviewers were not supplied. **Updated:** 7 November 2026.

## Goal and route

Implement [M3's task](../protocol/03-1-Task-and-Splits.md), [evaluation boundaries](../protocol/03-2-Evaluation-and-Comparisons.md) and [interface](../protocol/03-3-Interface-Spec.md): **sources → validated events/identities → causal features → chronological full/pilot splits → separate annotations → verified local outputs**.

The data package imports neither models nor evaluation. It supplies preparation, not neural training, samplers or experiment orchestration. Current acceptance includes the later repairs, not just the earlier delivery. Historical evidence is retained below and is not a newly executed run.

## Step 1 — Validate sources and establish identities

The supplied `cert_r5.2_subset.zip.rar` is RAR v5; external extraction supplied `needed for now` with logon.csv, device.csv, LDAP/2009-12.csv, answers/insiders.csv and 99 r5.2 incident CSVs across four scenarios.

| Checked input/result | Count |
|---|---:|
| Session / device events | 1,810,070 / 836,984 |
| Total events | 2,647,054 |
| Users / computers | 2,000 / 2,004 |
| Distinct incident observations / represented incidents | 3,300 / 97 of 99 |

Validate required/exact activity headers, timestamps, relation/action domains, LDAP uniqueness and many-to-one user joins. Both raw streams had zero duplicate IDs/exact records. Duplicate `(relation_id,raw_id)` fails; equal payloads with different legitimate IDs remain. Every event user matched initial LDAP; preserve 30 missing departments and load no later snapshot.

Use separate contiguous user/computer namespaces assigned by first occurrence in canonical chronology. Future entities cannot renumber earlier ones. Mappings identify entities only, never predictive spelling/magnitude or proof of future availability. Keep raw_id/event_idx/split administrative and exclude file_tree; there are no USB nodes.

## Step 2 — Order records and compute earlier-history features

Sort `(timestamp, relation_id, action_id, raw_id)` with Unicode-code-point raw-ID ordering, then event_idx=0…N−1. Codes are session=0/device=1 and Logon=0/Logoff=1/Connect=2/Disconnect=3. Timestamps remain naive datetime64[ns]; no invented timezone/UTC conversion.

For each timestamp group, calculate every feature against strictly earlier records, then commit all genuine events. There are six scopes: user/computer/pair × session/device. Each has nullable elapsed seconds and a boolean indicator, plus raw counts over 3600s/86400s. Count windows [t−W,t) include their left edge and exclude simultaneous events. Deques expire old records with amortized linear work for fixed windows.

**Example:** Alice logs into PC-7 at 09:00 and connects at 09:07. If no newer eligible pair session exists, pair-session elapsed=7×60=420 seconds. A second 09:07 record cannot change that feature. First observations have null elapsed/false indicators, not a zero observed gap; available elapsed is strictly positive.

Genuine incident-associated history stays. Missing action partners are not repaired into known session/USB lifecycles. These summaries are features, not four anomaly explanations.

Fit role/department vocabularies on applicable training targets: nonnegative category IDs, −1 missing and −2 nonmissing/unseen. Full/pilot vocabularies are independent. Keep elapsed/count columns raw. Optional frozen numerical transform is log1p → zero imputation → training-only population standardization, with constant scale=1; preserve masks separately and diagnostic elapsed medians. Warmup is excluded from fitting. Existing forest fits its own transforms, so applying both would double-transform.

## Step 3 — Partition without inspecting labels

Full warmup is [2010-01-02,2010-01-09). After warmup use ceil(0.70N), ceil(0.85N), advancing each boundary through its complete timestamp group. This is combined-stream chronology by event count, not per relation/user. Measured outputs are:

| Partition | Events | Session / device events | Incident observations | Represented incidents |
|---|---:|---:|---:|---:|
| Warmup | 39,008 | 26,723 / 12,285 | 0 | 0 |
| Train | 1,825,644 | 1,247,783 / 577,861 | 2,016 | 53 |
| Validation | 391,196 | 268,332 / 122,864 | 814 | 40 |
| Test | 391,206 | 267,232 / 123,974 | 470 | 26 |
| Total | 2,647,054 | 1,810,070 / 836,984 | 3,300 | 97 distinct overall |

| Partition | First observed timestamp | Last observed timestamp |
|---|---|---|
| Warmup | 2010-01-02 02:24:51 | 2010-01-08 23:56:58 |
| Train | 2010-01-09 00:00:03 | 2010-12-21 07:33:00 |
| Validation | 2010-12-21 07:33:24 | 2011-03-11 11:02:33 |
| Test | 2011-03-11 11:02:40 | 2011-06-02 06:38:55 |

Incidents overlap across partitions: do not add those counts as independent incidents. The manifest records inclusive actual last timestamps and exact membership digests; no group crosses a boundary.

**Pilot:** [2010-01-09,2010-03-09), two calendar months from warmup end (`DateOffset(months=2)`), all targets within global training, original warmup and group-preserving 70/30 split. The endpoint was made executable before annotation inspection and follows the agreed M3 rule.

| Pilot partition | Events | Session / device events | Incident observations |
|---|---:|---:|---:|
| Warmup | 39,008 | 26,723 / 12,285 | 0 |
| Train | 225,251 | 154,220 / 71,031 | 0 |
| Validation | 96,521 | 66,454 / 30,067 | 0 |

Pilot training ends 2010-02-18 16:15:00; validation begins 16:15:09 and ends 2010-03-08 23:56:37. Across the pilot, 2,000 users/2,004 computers are active; validation has 1,993/1,997. Keep original global IDs and distinct full/pilot manifests/preprocessing. No pilot positives means undefined AP/AUROC: fixed mechanics/resource schedules only, no favorable slice search or detection selection. Full validation later supports label-informed selection.

## Step 4 — Join annotations separately after preparation choices

Construct events/splits/features/vocabularies before opening answer files. Then match answers using log type+raw ID and verify exact timestamp/user/computer. All 3,300 selected answers matched with no metadata mismatch. Incident IDs retain original filename stems; scenario IDs derive from source index/filename, checked against insiders.csv's 99 r5.2 entries. Keep multiple memberships as lists, never duplicate event rows.

Observed Parquets contain ten canonical columns plus causal values/indicators/counts, no labels/original endpoint strings/file_tree. Annotation Parquets contain only event_idx, label, incident_ids and scenario_ids, explicitly Arrow list<string> even for all-background partitions. Aggregate label counts audit the preparation, never choose splits/features/clean periods. Matches can include preparation; background is not verified benign.

## Step 5 — Publish verified local outputs and load safely

A **manifest** binds a preparation to its actual inputs and outputs. It records source SHA256/sizes, code/environment/protocol/order, audits, split counts/time bounds/relations, incident/scenario mapping and overlap, membership digests, artifact hashes and independent preprocessing paths.

Write into a temporary sibling directory → reopen/check schema, alignment, exact membership/counts/boundaries/hashes → publish only if valid. Existing output roots fail; failed preparation removes only its own temporary root. Loaders validate canonical requested paths before reading, then checksums and content/membership; annotation checks include types, labels/memberships and mapping consistency. Matching checksums alone are insufficient.

`load_development` opens only warmup/train/validation events; annotations require a separate evaluator call. Holdout requires explicit allow_test=True and pilot has no test partition. This is an accidental-access guard, not filesystem security or a no-prior-exposure claim. Preparation may inspect test integrity, never test behavior for selection.

<details>
<summary>Exact files and implementation responsibilities</summary>

| File | Responsibility |
|---|---|
| `src/data/schema.py` | Independent canonical schema, elapsed/mask names, category sentinels, observed-table validation. |
| `src/data/features.py` | Timestamp-group feature pass, rolling counts, train-only context encoding and optional frozen transforms. |
| `src/data/pipeline.py` | Raw ingestion, entity joins, ordering, full/pilot splits, annotation joins, Parquet output, manifest, atomic publication, readback checks, CLI. |
| `src/data/loaders.py` | Checksum-validated development/evaluator loading and explicit held-out test gate. |
| `tests/test_data_pipeline.py` | Raw-format fixture, independent feature oracle, negative tests, split/preprocessing checks, roundtrip/manifest checks, existing-adapter integration. |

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

</details>


Keep sources, mappings, labels, manifest/data outputs local under M2's recorded use scope; publish code/suitable aggregate evidence only. Retain attribution/both notices; the supplied subset lacked the older license.txt. Local artifacts now live under `/Users/hsen/Desktop/CERT r5.2/prepared_m4_41_v2/`, grouped into manifests/mappings/preprocessing/development/holdout; sources stayed unchanged.

## Verification, repairs and acceptance

**Current issue result:** repaired full preparation/readback passed with official counts, all 103 input hashes unchanged and 162 independent elapsed/count comparisons across nine development events/six scopes. Development alignment/default test rejection passed. This is preparation verification, not neural correctness, baseline benefit or real held-out detection evaluation.

**Use existing output:** `verify_prepared` verifies the current root; do not overwrite it. [START_HERE](../../START_HERE.md) supplies setup and commands. For a deliberate new preparation, choose a new output directory.

<details>
<summary>Original delivery verification (historical)</summary>

- Full supplied-data preparation completed with expected official counts enforced.
- All generated event and annotation Parquets were reopened; dtypes, exact identity alignment, label counts, disjoint/complete partition membership, strict boundary separation and checksums were validated.
- The 15 new Issue 4.1 tests passed, including parameterized malformed-input cases and optional existing-baseline integration.
- All 18 existing baseline causality tests passed. The new tests also exercise all three existing classical adapters.
- The final combined source/test suite completed with **40 passed** in 35 seconds. Earlier executions intermittently failed the unchanged 4.3 resource-tracker integration test because it recorded `peak_ram_mb = 0.0`; the final run passed without modifying that source. Treat this as a resource-measurement portability concern, not a detection or data-preparation result.
- An independent direct-history oracle checked sampled real development rows across all six scopes and both rolling windows. This verifies feature definitions separately from the implementation's state pass.

See `verification/issue41_verification.json` for machine-readable measured counts, versions, checksums and verification outcomes. Preparation and small-fixture adapter checks do not establish baseline detection performance, neural-model correctness, or deployment guarantees.

</details>


<a id="11--repair-record-7-november-2026"></a>

<details>
<summary>Repair/revalidation record — 7 November 2026</summary>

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

</details>


Earlier integration concerns—deterministic daily ties, incident/scenario separation, manifest propagation, resource tracking and final replay fixtures—were assigned to 4.2–4.4 and are now recorded as completed in their reports. They are not open M4 blockers. Issue 4.1 and M4 remain accepted; M8 owns cross-machine reproduction. Readability changes neither the implementation nor historical evidence.

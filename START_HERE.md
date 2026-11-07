# Issue 4.1 installation and run guide

This guide applies to the checked-out ADTG repository. The data pipeline, baseline/evaluator modules and tests are already included; no code ZIP needs to be extracted. CERT records and prepared Parquet data are kept separately on local PCs.

## Included data-pipeline files

| Included path | Purpose |
|---|---|
| `src/data/__init__.py`, `schema.py`, `features.py`, `pipeline.py`, `loaders.py` | Preparation and explicit split loading |
| `tests/test_data_pipeline.py` | Data checks and fixture adapter integration |
| `docs/data/04-1-Canonical-Data-Pipeline.md` | Implementation report |
| `requirements-issue41.txt` | Data preparation dependencies |
| `.gitignore` | Existing exclusions for local artifacts |
| `verification/issue41_verification.json` | Historical aggregate evidence; no raw records |

The [M4 plan](Plan/Milestones/04-Pipeline-and-Baselines.md) records checks in order. Commands below do not establish milestone completion. `requirements.txt` includes the data requirements and adds baseline/evaluator dependencies. Do not copy data archives or prepared data into GitHub. Input files may stay in any accessible local folder outside this repository.

## 1. Extract the dataset locally

Extract `cert_r5.2_subset.zip.rar` using 7-Zip or WinRAR. Despite its name, it is a RAR archive, not a ZIP. Choose the extracted **`needed for now`** directory as the input root. Its immediate contents must be:

```text
logon.csv
device.csv
LDAP/2009-12.csv
answers/insiders.csv
answers/r5.2-1/*.csv
answers/r5.2-2/*.csv
answers/r5.2-3/*.csv
answers/r5.2-4/*.csv
```

The pipeline reads the extracted files. RAR extraction software is not a Python runtime dependency.

## 2. Install and test

Open a terminal in the repository root. Windows PowerShell commands:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-issue41.txt
python -m pytest tests/test_data_pipeline.py -v
```

On macOS/Linux activate with `source .venv/bin/activate`. Install `requirements.txt` instead for the complete baseline/evaluator setup. The data-only setup intentionally skips the optional baseline adapter test when those dependencies are absent.

The new pipeline is independent of `src.models` and `src.eval`. Its optional adapter test skips when those packages are absent. With the existing project files present, that test runs all three classical baselines on the raw-format fixture.

## 3. Prepare the real dataset

Change only the input path to your actual extracted directory:

```powershell
python -m src.data.pipeline --input-root "C:\Datasets\needed for now" --output-root "local_data\cert_r52_v1"
```

The output root must not already exist. To rerun, use another version directory such as `local_data\cert_r52_v2`. Existing outputs are never overwritten. All data and runtime manifests stay local.

The command validates official full-stream counts, prepares the full and pilot variants, writes Parquet artifacts and the manifest, then reopens and checks them. The final directory appears only after successful checks.

The required manifest is generated at:

```text
local_data/cert_r52_v1/manifests/split_manifest_v1.json
```

It contains the actual split counts, boundaries, source checksums, membership digests, artifact paths/checksums, label coverage, and incident overlap. Commit the code/report; keep this data-specific manifest local under the recorded project scope.

## 4. Load development events

```python
from src.data.loaders import load_development, load_annotations

root = "local_data/cert_r52_v1"
parts = load_development(root, dataset="full")
warmup_df, train_df, val_df = parts["warmup"], parts["train"], parts["val"]

# Only the evaluator should load this separate table:
val_annotations = load_annotations(root, "val", dataset="full")
```

For the pilot, replace `dataset="full"` with `dataset="pilot"` on both calls. Do not combine full and pilot role/department encodings: they have separate training-fitted vocabularies. The pilot preserves global `event_idx` values and uses its own manifest entry.

Model-facing tables contain raw elapsed seconds, masks, and raw causal counts. Existing Isolation Forest fits its own transformations, so **do not standardize these tables first**. The saved preprocessing JSON provides a frozen optional transform and train-only category mapping for later models; `src.data.features.TrainOnlyPreprocessor` implements those definitions.

## 5. Run the integrated development baselines

Install `requirements.txt`, then run the fixed pilot/full-validation plan into a new local directory:

```sh
python -m src.eval.experiments --prepared-root "/Users/hsen/Desktop/CERT r5.2/prepared_m4_41_v2" --output-root "/Users/hsen/Desktop/CERT r5.2/prepared_m4_41_v2/runs/m4_v1"
```

Use your own local paths. Existing output roots are rejected; preserve earlier runs rather than overwriting them. The plan fixes configurations/seeds and a per-run time cap before metrics, verifies replay against the actual manifest, saves checkpoints/predictions/evaluation/checksums and compares a fresh-process EdgeBank repeat. It exposes no real-test option. See [04.4 Integration and Runs](docs/baselines/04-4-Integration-and-Runs.md) for fixed M4 settings, results and the reproduction recipe deferred to M8. These runs verify execution; fair tuning of all three baselines belongs to M6 before frozen final testing.

For a custom call to `run_detector_evaluation`, pass `split_manifest` with the actual manifest SHA-256, dataset name and partition records. Use frames returned by the loaders so their preparation identities remain attached. Bare fixture frames are supported for tests but do not establish production provenance.

## 6. Final-test access — M6 only

Development loading never opens the held-out event or annotation Parquets. M4 checks this lifecycle on artificial fixtures only. In M6, after freezing the selected model, preprocessing and evaluation choices, explicit access is:

```python
from src.data.loaders import load_events, load_annotations

test_df = load_events(root, "test", allow_test=True)
test_annotations = load_annotations(root, "test", allow_test=True)
```

For final testing, restore the selected checkpoint and replay warmup + training + validation before scoring test. When using `run_detector_evaluation` with an already fitted selected model, use `fit_detector=False`, a recorded `checkpoint_id`, and `additional_prefix_dfs=(val_df,)`. A flag is an accidental-access guard, not an operating-system access-control boundary.

## Optional output verification

```python
from src.data.pipeline import verify_prepared
print(verify_prepared(root))  # Development artifacts only.
# Preparation/integrity checks may explicitly include held-out files:
print(verify_prepared(root, include_test=True))
```

The aggregate report lists exact measured counts and the test results. No neural detector has been trained by Issue 4.1.

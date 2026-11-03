# Issue 4.1 installation and run guide

This ZIP is an **addition** to the existing ADTG repository. Extract it into the repository root (the folder already containing `src/`, `tests/`, and `docs/`). It contains no CERT records, prepared Parquet data, or replacement baseline/evaluator modules.

## Exact GitHub destinations

| Included path | Action |
|---|---|
| `src/data/__init__.py` | Add |
| `src/data/schema.py` | Add |
| `src/data/features.py` | Add |
| `src/data/pipeline.py` | Add |
| `src/data/loaders.py` | Add |
| `tests/test_data_pipeline.py` | Add |
| `docs/data/04-1-Canonical-Data-Pipeline.md` | Add the Issue 4.1 report |
| `requirements-issue41.txt` | Add alongside existing requirements |
| `gitignore-issue41.txt` | Append its entries to your existing `.gitignore` |
| `verification/issue41_verification.json` | Optional aggregate verification evidence; no raw records |

Keep the existing `src/models/`, `src/eval/`, and their tests. There is no need to overwrite them. Do not copy the supplied data archive into GitHub.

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
python -m pip install -r requirements-issue41.txt
python -m pytest tests/test_data_pipeline.py -v
```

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

## 5. Connect the existing baselines

```python
from src.models import EdgeBankDetector
from src.eval import run_detector_evaluation

predictions, evaluation, tracker = run_detector_evaluation(
    EdgeBankDetector(),
    train_df=train_df,
    warmup_df=warmup_df,
    target_df=val_df,
    annotations_df=val_annotations,
    model_name="edgebank",
    split="val",
    seed=42,
    train_applicable=False,
    output_dir="local_data/baseline_runs",
)
```

This demonstrates the connection only. Issue 4.4 still owns the integrated experiment runner and metric-policy reconciliation described in the report. The existing convenience runner does not accept a split-manifest argument; production integration should pass the actual manifest identity to `evaluate_predictions` instead of relying on its fallback identity.

## 6. Final-test access

Development loading never opens the held-out event or annotation Parquets. After selecting/fixing the model and preprocessing, explicit access is:

```python
from src.data.loaders import load_events, load_annotations

test_df = load_events(root, "test", allow_test=True)
test_annotations = load_annotations(root, "test", allow_test=True)
```

For final testing, restore the selected checkpoint and replay warmup + training + validation before scoring test. When using `run_detector_evaluation` with an already fitted selected model, use `fit_detector=False` and `additional_prefix_dfs=(val_df,)`. A flag is an accidental-access guard, not an operating-system access-control boundary.

## Optional output verification

```python
from src.data.pipeline import verify_prepared
print(verify_prepared(root))  # Development artifacts only.
# Preparation/integrity checks may explicitly include held-out files:
print(verify_prepared(root, include_test=True))
```

The aggregate report lists exact measured counts and the test results. No neural detector has been trained by Issue 4.1.

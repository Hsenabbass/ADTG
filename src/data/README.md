# Canonical CERT preparation

Run from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-issue41.txt
python -m src.data.pipeline --input-root "C:\Datasets\needed for now" --output-root "local_data\cert_r52_v1"
python -m pytest tests/test_data_pipeline.py -v
```

On macOS/Linux activate with `source .venv/bin/activate`. Use Python 3.10 or newer. `requirements-issue41.txt` is the data-only setup; `requirements.txt` includes it and adds the baseline/evaluator dependencies. Use the latter for all integration tests. The pipeline accepts **extracted** raw files, validates complete CERT r5.2 session/device counts, and refuses to overwrite an existing output directory. Inputs can stay outside the repository.

- `schema.py`: canonical names/types, constants, and `validate_events`.
- `features.py`: `compute_causal_features`, `count_columns`, `TrainOnlyPreprocessor`.
- `pipeline.py`: `read_sources`, `assign_splits`, `prepare_variants`, `read_annotations`, `build_pipeline`, `verify_prepared` and CLI.
- `loaders.py`: `load_development`, `load_events`, `load_annotations`.

No imports from `src.models` or `src.eval`. Annotations are kept in separate files and never returned by `load_development`. Full/pilot preprocessing is fitted independently on training targets. Loaders check canonical paths before opening files, then validate schema, checksums and exact partition membership. Test loading requires explicit `allow_test=True`; a development manifest entry pointing at holdout is rejected. Counts must be nonmissing nonnegative integers for the manifest's declared windows. New preparations record protocol `03-Main-2026-11-04`; older verification records remain historical.

See `START_HERE.md` and `docs/data/04-1-Canonical-Data-Pipeline.md` for commands, historical counts and remaining M4 work. Full-data revalidation passed on 7 November 2026 and teammate approval was reported by the project owner; see the report for acceptance evidence. Keep raw/processed data local; commit code, tests and reports.

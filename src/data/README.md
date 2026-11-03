# Canonical CERT preparation

Run from the repository root:

```powershell
python -m src.data.pipeline --input-root "C:\Datasets\needed for now" --output-root "local_data\cert_r52_v1"
python -m pytest tests/test_data_pipeline.py -v
```

Use Python 3.10 or newer. Dependencies are listed in `requirements-issue41.txt` at the repository root. The pipeline accepts **extracted** raw files, validates complete CERT r5.2 session/device counts, and refuses to overwrite an existing output directory.

- `schema.py`: canonical names/types, constants, and `validate_events`.
- `features.py`: `compute_causal_features`, `count_columns`, `TrainOnlyPreprocessor`.
- `pipeline.py`: `read_sources`, `assign_splits`, `prepare_variants`, `read_annotations`, `build_pipeline`, `verify_prepared` and CLI.
- `loaders.py`: `load_development`, `load_events`, `load_annotations`.

No imports from `src.models` or `src.eval`. Annotations are kept in separate files and never returned by `load_development`. Full/pilot preprocessing is fitted independently on their respective training targets. Test loading requires explicit `allow_test=True`.

See `START_HERE.md` and `docs/data/04-1-Canonical-Data-Pipeline.md` for installation paths, measured counts, field semantics, and the remaining 4.4 integration decisions. Keep all raw and processed data local; commit the code, tests and report.

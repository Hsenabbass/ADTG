# Reproduce the M3 benchmarks

Use the [project walkthrough](../docs/Research-Walkthrough.md) to read the methods and results. This guide gives the setup for a single model replay and the full benchmark reproduction. Run all commands from the repository root.

## Check the published results

The check needs Python 3.11 or later and no extra packages or datasets. It recalculates the headline values and verifies the split, frozen code, and checkpoint hashes. Expect 91.69% mean Isolation Graph AUROC and a +5.58 percentage point mean paired effect for GraphMixer.

```sh
python3 -B benchmarks/review/reproduce.py verify
```

## Install

The verified environment uses Python 3.13 and pinned NumPy, pandas, scikit-learn, PyTorch, DuckDB and PyTorch Geometric versions. The original fits used macOS on an Apple Silicon CPU. No GPU or database service is required. [Requirements](../requirements-tgn.txt)

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-tgn.txt
.venv/bin/python -m pip check
```

## Quick model replay

After [installing the Python environment](#install), download and prepare only SPEDIA, then replay seed 42 with the included Isolation Graph weights. The original CSV is about 46 MB. This runs without the graph baseline source archives or a fresh fit.

```sh
.venv/bin/python -B benchmarks/review/reproduce.py download spedia
.venv/bin/python -B benchmarks/review/reproduce.py prepare spedia
.venv/bin/python -B benchmarks/review/reproduce.py replay spedia --seed 42
```

Expect **91.58% test AUROC** and **100 labeled alerts out of 100 reviewed**. SPEDIA's test set has 10,244 positives among 10,836 events. Replay writes its metrics to `runs/m3-review/replay/spedia/42/result.json`. [Original SPEDIA release](https://zenodo.org/records/15525713) · [Published result for each seed](../Final-Benchmark/ig-r-on-results.json)

## Install the graph baseline sources

For the graph baselines and their synthetic check, extract the two pinned upstream archives.

```sh
mkdir -p local_outputs/m1-competitors/sources
curl -fLsS https://codeload.github.com/timpostuvan/CTDG-link-anomaly-detection/tar.gz/de599d13401da64a55357332956b479d853e83d0 \
  | tar -xz -C local_outputs/m1-competitors/sources
curl -fLsS https://codeload.github.com/timpostuvan/TGB-link-anomaly-detection/tar.gz/3688cc67b1f8851fb4c1916fcff3587b5e9a2716 \
  | tar -xz -C local_outputs/m1-competitors/sources
.venv/bin/python -B R-Benchmark/check_models.py
```

Expect 16 finite scores per arm, zero swaps per R-off arm and four per R-on arm on the synthetic stream. This check exercises all six arms without downloading benchmark datasets. [Graph adapters and implementation checks](../R-Benchmark/README.md)

## Obtain the frozen inputs

| Dataset | Original download and local layout | Test metric unit |
| --- | --- | --- |
| CERT r5.2 | Download `r5.2.tar.bz2` and `answers.tar.bz2` from the [CERT collection](https://doi.org/10.1184/R1/12841247.v1). Put `file.csv`, `logon.csv`, and `device.csv` in `Data/CERT/r5.2/` and extract the answer archive to `Data/CERT/answers/` so the `r5.2-*` folders are directly inside it. The activity archive is 11.1 GB compressed. Only these three observation CSVs are read. [Official file catalog](https://api.figshare.com/v2/articles/12841247) | Event |
| ATLASv2 EDR | `download atlas` retrieves the PIDSMaker Parquet export under `Data/ATLASv2/EDR/` and the ten scenario annotations under its `ground_truth/` directory. The export is about 160 MB. The downloader uses the frozen [Parquet revision](https://huggingface.co/datasets/pidsmaker/datasets/tree/aef861959a3351f9f5743ef96e4f49ba6c17b028/atlasv2_edr) and [annotation revision](https://github.com/ubc-provenance/PIDSMaker/tree/79ed2fa926d52ce48b0d2c65b68f56453cc653c1/ground_truth/orthrus/atlasv2_edr). | Incident node by maximum incident event score |
| SPEDIA v2 | `download spedia` retrieves the [Zenodo v2 CSV](https://zenodo.org/records/15525713) to `Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv` (about 46 MB). | Event |

The download helper uses `curl` and verifies each source against the [split manifest](m3-benchmark-v1.json). It accepts existing files with a matching digest. Review the source terms before accessing the data. Store observations and evaluation annotations separately during preparation. The repository distributes aggregate evidence and trained tensors. Keep source data, raw identifiers, answer keys and per-event outputs in the ignored `Data/`, `local_data/`, and `runs/` directories.

```sh
python3 -B benchmarks/review/reproduce.py download atlas
python3 -B benchmarks/review/reproduce.py download spedia
```

## Prepare and preflight

Prepare just one dataset for a checkpoint replay, or all three for the full comparison. Prepared arrays must match the published digests. A repeated `prepare` verifies that dataset’s existing arrays.

```sh
for dataset in cert atlas spedia; do
  .venv/bin/python -B benchmarks/review/reproduce.py prepare "$dataset" || exit 1
done
.venv/bin/python -B benchmarks/run_benchmarks.py preflight
```

| Dataset | Train events | Validation events | Test events | Test positives / evaluated units |
| --- | ---: | ---: | ---: | ---: |
| CERT | 341,674 | 73,214 | 73,218 | 98 / 73,218 events |
| ATLAS | 612,501 | 131,250 | 131,250 | 34 / 31,707 nodes |
| SPEDIA | 50,575 | 10,839 | 10,836 | 10,244 / 10,836 events |

All models take the same chronological observations and eligible events. Keep tied timestamps together and use only earlier history. Validation selects from three registered settings per model and seed. The operational queue takes up to 100 events per source day. Read the [evaluation protocol and exposure audit](../docs/milestones/03-Benchmarking-and-Paper.md#shared-evaluation-settings-and-sample-audit) for selection, label coverage and caveats.

## Replay weights or refit Isolation Graph

The [weight index](../Final-Benchmark/weights/README.md) identifies the exact checkpoints and validation-selected epochs. For a quick run, replay one seed on a prepared dataset. Omit `--seed` to run all three seeds. The replay rebuilds the training-only normalization and isolation trees, loads the checkpoint, and advances the temporal model over the observed history before scoring the test events. Use `refit` to select the epoch on validation and train a new set of weights.

```sh
.venv/bin/python -B benchmarks/review/reproduce.py replay spedia --seed 42
.venv/bin/python -B benchmarks/review/reproduce.py refit spedia --seed 42
```

Both commands report the test AUROC and compare it with the published run. Expect **91.58%** for SPEDIA seed 42. Scores and metrics go under `runs/m3-review/`. Change `spedia` to `cert` or `atlas` after preparing that dataset. The results record shows the [expected value for each dataset and seed](../Final-Benchmark/README.md#recorded-isolation-graph-result).

## Recreate both benchmark tables

After setup and preflight, use a fresh checkout or a fresh run directory at `runs/m3-benchmark-v1/` for a new fit. `overnight` selects and freezes all settings before test replay. The default of three workers runs one process per dataset. Use `--workers 1` to reduce concurrent memory demand. The largest runs take hours on CPU. A repeated phase resumes completed jobs under the same contract. On macOS, keep the machine awake during long runs to make timing interpretable.

```sh
.venv/bin/python -B benchmarks/run_benchmarks.py overnight
.venv/bin/python -B benchmarks/review/reproduce.py compare
for dataset in cert atlas spedia; do
  .venv/bin/python -B benchmarks/review/reproduce.py refit "$dataset" || exit 1
done
```

The launcher writes 27 paired graph comparisons to `runs/m3-benchmark-v1/paired-results.json` and 54 competitive rows to `runs/m3-benchmark-v1/competitive-results.json`. The competitive file imports the [published Isolation Graph rows](../Final-Benchmark/ig-r-on-results.json). The separate `refit` commands recreate those rows and check the selected epoch, ranking and queue metrics. Baseline `compare` checks selected settings and aggregate results. For AUROC and average precision, the rerun check allows **0.10 percentage points** of numerical variation across environments, small relative to the observed headline gaps. Queue counts must match exactly. Report any near-zero difference as sensitive to such variation. On the reference environment, compare score hashes as an additional exact check.

[M3 benchmark report](../docs/milestones/03-Benchmarking-and-Paper.md) · [Detailed rubric answers](../docs/Research-Walkthrough.md#research-rubric)

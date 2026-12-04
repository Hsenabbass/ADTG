# ADTG

ADTG studies whether explicit cross-relation training (R) improves anomaly ranking in heterogeneous temporal graphs. The candidate table compares the original tuned Isolation Graph run and its fixed-preprocessing reproduction with four baselines. M1 and M2 are closed. M3 carries the candidate comparison forward, and M4 covers benchmarking and the paper. Start with the [research plan](Plan/README.md) and [latest results](docs/milestones/03-Model-Development.md).

- [Research prospectus](Research%20Prospectus/paper.pdf)
- [Editable LaTeX source](Research%20Prospectus/paper.tex)
- [Reading library](Reading%20Library/README.md)
- [Course backup and four-dataset results](docs/milestones/01-Competitor-Reproduction.md#course-project-backup)
- [Course regulations](Project%20Regulations.pdf) · [Grading rubric](Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf) · [Grading slides](Course%20Regulations/EECE490%20-%20Project%20grading%20slides.pdf)
- [Research records and experiments](docs/README.md)

## Run the experiments

Use Python 3.13 from the repository root. The dependency versions match the recorded M1 replay environment.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-tgn.txt
.venv/bin/python -B tools/check_m2_neighbor.py
```

Extract the CERT r5.2 observations under `Data/CERT/r5.2` and the answer archive under `Data/CERT/answers`. The M1 report documents the five-model comparisons on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. It gives the setup and commands for those benchmarks. [M1 benchmark and setup](docs/milestones/01-Competitor-Reproduction.md) · [Active runners](docs/milestones/03-Model-Development.md#reproduce-the-active-runs)

## Local storage

- `Data/` holds datasets and their supporting files, including CERT archives, answer keys, prepared event tables, and download logs. Keep observation files separate from answer keys. Record source release names and verified checksums. [Official CERT collection](https://doi.org/10.1184/R1/12841247.v1)
- `baselines/` holds the saved baseline bundles used as experiment references.
- `runs/` holds local experiment outputs, including scores, metrics, and reviews.

Git ignores the datasets, generated baseline bundles, and run outputs.

[Past experiments](docs/past-experiments/README.md) are available for optional review.

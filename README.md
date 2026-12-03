# ADTG

Research on anomaly detection in heterogeneous temporal graphs. ADTG is the main repository for the prospectus, code, and experiment records.

- [Research prospectus](Research%20Prospectus/paper.pdf)
- [Editable LaTeX source](Research%20Prospectus/paper.tex)
- [Reading library](Reading%20Library/README.md)
- [Four-milestone research plan](Plan/README.md)
- [Research records and experiments](docs/README.md)

## Run the experiments

Use Python 3.13 from the repository root. Install the dependencies with `python3.13 -m pip install -r requirements-tgn.txt` in a virtual environment.

Extract the CERT r5.2 observations under `Data/CERT/r5.2` and the answer archive under `Data/CERT/answers`. The M1 report documents the five-model comparisons on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. It gives the setup and commands for those benchmarks. The earlier three-relation study gives the commands for the original ADTG runs. [M1 report](docs/milestones/01-Competitor-Reproduction.md) · [Three-relation study](docs/Three-Relation-Study.md)

## Local storage

- `Data/` holds datasets and their supporting files, including CERT archives, answer keys, prepared event tables, and download logs. Keep observation files separate from answer keys. Record source release names and verified checksums. [Official CERT collection](https://doi.org/10.1184/R1/12841247.v1)
- `baselines/` holds the saved baseline bundles used as experiment references.
- `runs/` holds local experiment outputs, including scores, metrics, and reviews.

Git ignores the datasets, generated baseline bundles, and run outputs.

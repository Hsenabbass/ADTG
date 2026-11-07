# Cross-relation anomaly detection in temporal graphs

This repository holds a research study on event-level anomaly detection in heterogeneous temporal graphs. The question is whether explicitly learning dependencies between relation types improves anomaly scores based on each event and its preceding history. Cybersecurity is the initial evaluation domain. The [M3 study protocol](docs/protocol/03-Main.md) is agreed; M4 now reviews and completes the existing data pipeline, classical baselines and evaluation tools. Concrete neural-model design follows in M5.

## Where work belongs now

| Folder | Purpose |
|---|---|
| [`Plan/`](Plan/README.md) | Current direction, milestones, owners, decisions, and links to evidence. |
| [`docs/`](docs/README.md) | Research findings, the approved hypothesis, and data feasibility evidence. |
| [`Related Papers/`](Related%20Papers/) | Local reading copies of background papers. |
| [`Guidelines/`](Guidelines/) | Course requirements and proposal instructions. |
| [`LaTeX/`](LaTeX/) | Earlier topic exploration and proposal sources. |

Implementation lives in `src/data`, `src/models` and `src/eval`, with checks in `tests`. Use [START_HERE](START_HERE.md) for local data preparation and the [M4 plan](Plan/Milestones/04-Pipeline-and-Baselines.md) for review order and outstanding acceptance checks. Keep each finding in one document and link it from the relevant milestone. The [project plan](Plan/README.md) is the current source of direction; earlier proposals are background.

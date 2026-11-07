# Cross-relation anomaly detection in temporal graphs

This repository holds a research study on event-level anomaly detection in heterogeneous temporal graphs. The question is whether explicitly learning dependencies between relation types improves anomaly scores based on each event and its preceding history. Cybersecurity is the initial evaluation domain. The [M3 study protocol](docs/milestones/03-Study-Design.md) is agreed; M4's pipeline, evaluation tools and fixed-configuration baseline runs are verified and team-approved. M5 develops the neural model; M6 fairly tunes all three classical baselines alongside learned comparisons before frozen testing. Reproduction on another machine is assigned to M8.

## Where work belongs now

| Folder | Purpose |
|---|---|
| [`Plan/`](Plan/README.md) | Current direction, milestones, owners, decisions, and links to evidence. |
| [`docs/`](docs/README.md) | Research findings, the approved hypothesis, and data feasibility evidence. |
| [`Related Papers/`](Related%20Papers/) | Local reading copies of background papers. |
| [`Guidelines/`](Guidelines/) | Course requirements and proposal instructions. |
| [`LaTeX/`](LaTeX/) | Earlier topic exploration and proposal sources. |

Implementation lives in `src/data`, `src/models` and `src/eval`, with checks in `tests`. Use the [milestone report index](docs/README.md) for M1–M4 team reviews, [START_HERE](START_HERE.md) for local setup and runs, and the [M4 plan](Plan/Milestones/04-Pipeline-and-Baselines.md) for task tracking. Follow the [documentation standard](docs/DOCUMENTATION.md): one detailed file per issue and one simple report per milestone, outside `Plan/`. The [project plan](Plan/README.md) is the current source of direction; earlier proposals are background.

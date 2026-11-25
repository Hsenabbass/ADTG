# Cross-relation anomaly detection in temporal graphs

This repository studies event-level anomaly detection in heterogeneous temporal graphs. We ask whether teaching a model how different types of activity fit together improves its ability to rank unusual events. Cybersecurity is the initial evaluation domain. The [M3 study protocol](docs/milestones/03-Study-Design.md) is agreed, and M4 delivered the prepared data, evaluator and baseline implementations. [M5](docs/milestones/05-Model-Development.md) delivered the accepted Version 2 model and [local CPU and Apple GPU pilots](docs/models/05-6-Pilots-and-M6-Handoff.md). M6 will test matched learned comparisons and tune all three classical baselines fairly before frozen testing. Reproduction on another machine is assigned to M8.

## Where work belongs now

| Folder | Purpose |
|---|---|
| [`Plan/`](Plan/README.md) | Current direction, milestones, owners, decisions, and links to evidence. |
| [`docs/`](docs/README.md) | Research findings, the approved hypothesis, and data feasibility evidence. |
| [`Related Papers/`](Related%20Papers/) | Local reading copies of background papers. |
| [`Guidelines/`](Guidelines/) | Course requirements and proposal instructions. |
| [`LaTeX/`](LaTeX/) | Earlier topic exploration and proposal sources. |

Implementation lives in `src/data`, `src/models` and `src/eval`, with checks in `tests`. Use the [milestone report index](docs/README.md) for team reports, [START_HERE](START_HERE.md) for local setup and runs, and the [M5 plan](Plan/Milestones/05-Model-Development.md) for current model work. Follow the [documentation standard](docs/DOCUMENTATION.md): one detailed file per issue and one simple report per milestone, outside `Plan/`. The [project plan](Plan/README.md) is the current source of direction; earlier proposals are background.

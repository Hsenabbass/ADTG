# Issue 2.1 — CERT contents and graph mapping

**Status:** Issue #15 closed with project-owner approval.

**Updated:** 7 November 2026 (documentation consolidation; findings verified 26 October 2026).

**Contributors:** Codex (documentation); project owner approved issue completion on 26 October 2026. Individual teammate reviewer names were not recorded. Final milestone review remains pending.

**Main team reference:** [M2 report](../milestones/02-Data-Feasibility.md).

**Goal:** verify what the selected data contains, what its labels mean and how it maps to a temporal graph. Access/version/pair decisions are recorded in [issue 2.2](02-2-Access-and-Selection.md).

## Contents and event counts

Activity logs are CSV files. **One row records one action**, not a complete session, user or attack. Context includes 18 monthly employee-directory snapshots, psychometric information and decoy-file metadata; these are not counted as activity events.

| File | Recorded activity | Events | CSV size | Distinct labeled events |
|---|---|---:|---:|---:|
| **`logon.csv`** | Logon / Logoff | **1,810,070** | **123.90 MB** | **848** |
| **`device.csv`** | Connect / Disconnect, with directory-tree information | **836,984** | **75.72 MB** | **2,452** |
| `file.csv` | File Open / File Write, with to/from-removable-media flags | 887,621 | 407.90 MB | 2,004 |
| `email.csv` | Email sending and receiving | 17,361,575* | 9.42 GB | 1,126 |
| `http.csv` | Web activity | 58,960,449* | 30.15 GB | 3,896 |
| **All five streams** | Full collection | **About 79.86 million*** | **About 40.18 GB** | **10,326** |
| **Initial two streams** | Sessions and devices | **2,647,054** | **199.62 MB** | **3,300** |

Session, device and file totals were counted directly using two parsers. *Email/web totals are [published counts, Table 4.1](https://web.cs.dal.ca/~mheywood/Thesis/DucLe2021.pdf); their complete raw logs were not scanned. All label counts were checked against the official answer key.

**Use the actual schemas:** the release README's file section describes an older format. The inspected file CSV includes `activity`, `to_removable_media` and `from_removable_media`; its observed actions are File Open and File Write.


## Storage and initial scale

Sizes below use decimal MB/GB.

| Form | Storage | Basis |
|---|---:|---|
| Full r5.2 archive | **11.14 GB** | Official metadata |
| All extracted file contents | **40.18 GB** | Validated archive member sizes |
| Full archive plus extracted contents | **About 51.32 GB** | Before model files and working copies |
| Session + device CSVs | **199.62 MB** | Measured complete files |
| Those CSVs + initial directory snapshot + answer archive | **201.21 MB** | Measured inputs |
| Compact selected-data example | **59.50 MB** | Measured Parquet output, including context and evaluation labels |

The compact example retained every selected event, original ID, timestamp, user/computer mapping, relation, action and directory-tree value. All event fields, context and selected label memberships were checked after readback. It is a **storage feasibility example**, not a finalized pipeline or training-memory estimate.

Selected inputs plus this compact copy occupy **260.71 MB**. Budget **1 GB for selected-data preparation**; full-archive acquisition, model checkpoints and training caches require additional space.

Keep ordinary events rather than manufacturing a favorable class balance. The full selected collection is **not a proposed training size**. For example, January–February contains **314,124 selected events with no listed incident observations**. January–May already contains 12 labeled session events. Training size and chronological splits remain for Milestone 03; using labels to choose a reference period is label-informed selection.


## Relations, labels and history

`SESSION_EVENT` and `DEVICE_EVENT` are our modeling names. Start with **user and computer nodes** and two timestamped relation families:

| Relation | Source fields |
|---|---|
| **SESSION_EVENT** | `id, date, user, pc, activity` |
| **DEVICE_EVENT** | `id, date, user, pc, file_tree, activity` |

There are **995,082 Logon / 814,988 Logoff** actions and **419,734 Connect / 417,250 Disconnect** actions. Retain the four actions as attributes. Reconstruct history carefully: unlocks can appear as logons, some logons are intentionally missing, and a disconnect can be absent after shutdown.

`file_tree` lists directories, not a stable physical-drive ID. Every Connect includes the user's ID in this field, and each device user has one unchanged tree throughout the log. **It can act as an identity shortcut; do not treat it as evidence of changing file content or invent individual USB nodes.**

Activity CSVs have no binary label column. Match **log type + event ID**, verify date/user/computer, and retain incident/scenario membership. IDs are unique within each inspected raw stream; do not assume uniqueness across streams.

**All 3,300 selected labels and all 2,004 distinct file labels matched**, without date/user/computer mismatches. Two file events each appear under two incident files: the answer key has **2,006 file memberships but 2,004 distinct file events**. Preserve both memberships without counting an event twice.

Labels identify incident observations, including preparation—not necessarily intrinsically malicious actions. Do not label every action by an insider or every event within an incident window as an attack. Unmatched events are background under the generator's convention, rather than independently proven benign. Labels support validation/testing without entering the self-supervised loss.

The selected positive rate is **about 0.125%**; always predicting normal gives **99.88% accuracy**, so accuracy alone is misleading.

Every device event has a **strictly earlier session event for the same user/computer**. All 2,452 labeled device events follow a latest session action of Logon. This supports the mapping, but a simple missing-login rule would not identify these incidents. Cross-relation value must be tested beyond this near-universal dependency.


## Graph context, extensions and next steps

```text
09:00  User A → SESSION_EVENT → PC 9   [Logon]
09:07  User A → DEVICE_EVENT  → PC 9   [Connect]
```

Use only preceding history and organizational information available at event time. The December 2009 directory covers all 2,000 event users, with **48 roles and 23 nonempty department values**; 30 rows have an empty department. Preserve missing values and source calendar times; the timezone has not been established.

| Information | Patterns represented |
|---|---|
| **Structural** | Usual computers, shared machines and user neighborhoods. |
| **Temporal** | Working hours, repetition, elapsed time and behavioral changes. |
| **Contextual** | Action, role, department and carefully validated device attributes. |
| **Cross-relation** | Whether device activity fits preceding sessions and established behavior. |

**File activity is the preferred third relation**, introducing file actions and file nodes. Email and web activity can later introduce recipients and web resources. Keep original event identity when one observation produces several graph edges.

**Paper to learn from:** [FusionITD](https://doi.org/10.1186/s42400-026-00555-w) uses CERT r4.2/r5.2 with user/computer graphs and work/rest behavior statistics. We may reuse graph-mapping and feature ideas for study design, and its email/web analysis may inform later extensions. Keep our individual events; do not copy its first-150-days-benign assumption or hosted text APIs into our local-only setup. See the [brief paper review](../research/01-1-Paper-Review.md#fusionitd).

**Verification (26 October 2026):** complete session/device/file CSVs were checked independently with streaming CSV and pandas parsers, exact label joins, TAR-header size and extracted-file hash rechecks, two methods for strict prior-session matching, and compact-data readback. Email/web event totals remain published counts; no model was trained.

**Original handoff (26 October 2026):** Milestone 03 was to define scored events, training size, splits, history and evaluation; those rules are now agreed in the [main M3 protocol](../milestones/03-Study-Design.md). The licensing decision above applies to the agreed local research scope. The data can represent our target information; only experiments can establish whether explicit cross-relation learning improves detection.

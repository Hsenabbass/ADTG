# Milestone 2 — CERT data feasibility and selection

**Updated:** 7 November 2026

**Status:** Issues 2.1 and 2.2 closed with project-owner approval on 26 October 2026. Final teammate milestone review remains pending, including the FusionITD reuse note.

## Goal and transition from M1

M1 proposed studying whether explicit learning across relation types improves event detection. M2 checks whether real available research data can support that question, and chooses a manageable first dataset and pair of relations. It establishes feasibility, not model quality. M3 then decides exactly how to train, split and evaluate the study.

## Issue summaries

| Issue | Work and outcome | Detailed reference |
|---|---|---|
| 2.1 — Contents and graph mapping | Checked complete selected logs, exact label joins, storage, source fields and earlier session/device relationships. A user–computer event graph is feasible, with important label and identity limits. | [Contents and graph mapping](../data/02-1-Contents-and-Graph-Mapping.md) |
| 2.2 — Access and selection | Checked official access, release/stream coverage and local-use terms. Selected CERT r5.2 with session and device events. | [Access, versions and selection](../data/02-2-Access-and-Selection.md) |

The earlier combined dataset document has been divided between these issue files. This report is the only M2 overview; the plan tracks tasks and acceptance.

## Selection and method

CERT contains synthetic ordinary activity and insider incidents. It provides longer user histories and organizational context for our initial question. THEIA, LANL and AIT were considered for their different operational/detail/label tradeoffs; no common model benchmark was run.

Answer-key comparisons favored r5.2: session/device represents 97 of its 99 incidents across four scenario templates. The same pair represents 70 incidents in r4.2, which has three templates; r6.2 has only five incidents and the pair represents four. These are coverage comparisons, not performance scores.

All ten stream pairings were compared. Session/device keeps the graph simple, supplies session history for the full user population and leaves file/email/web activity for later work. For perspective, session/file represents 69 incidents, device/file 97 and session/email 99; broader coverage alone does not settle cost or research suitability.

Use **user → computer** events with two relation families: session (Logon/Logoff) and removable-device (Connect/Disconnect). One row is one action, not a complete session or attack. Preserve repeated actions and source identities. A physical USB identifier is unavailable: `file_tree` is an unchanged user-specific directory tree and embeds identity, so it cannot justify USB nodes or changing-content claims.

## Verified findings

| Finding | Result |
|---|---:|
| Session events | 1,810,070 |
| Device events | 836,984 |
| Selected total | 2,647,054 |
| Matched session/device incident observations | 848 / 2,452 |
| Total distinct selected incident observations | 3,300 |
| Represented incidents / source incidents | 97 / 99 |
| Users / computers | 2,000 / 2,004 |
| Users with device events | 447 |
| Source time span | 2 January 2010–2 June 2011 |

The December 2009 directory covers all event users, with 48 roles and 23 nonempty department values; 30 department rows are empty. Preserve missing context. The source timezone is unknown.

Every device event has a **strictly earlier session event for the same user–computer pair**. All 2,452 labelled device events follow a latest session action of Logon. This supports available cross-relation history, but means a simple missing-login rule cannot detect these observations. The learned objective must capture something beyond that near-universal relationship.

Match labels by stream plus raw event ID, then check date/user/computer. All 3,300 selected observations matched without metadata mismatches. Also verified were 2,004 distinct labelled file events with 2,006 incident memberships: two events belong to two incidents. Preserve multiple memberships without duplicating events.

Incident observations can include preparation, and unmatched events are not independently proven harmless. The 99 incidents repeat four templates; they are not 99 independent attack families. Coverage of an incident means at least one listed observation, not reconstruction of its full trace.

## Useful calculations and storage

The selected positive fraction and the accuracy of always predicting background are:

```math
\pi=\frac{3{,}300}{2{,}647{,}054}\approx0.001247=0.125\%,\qquad
\mathrm{Accuracy}_{\mathrm{background}}=1-\pi\approx99.88\%.
```


Here `π` is the answer-key matched fraction across the whole selected collection. This explains why accuracy alone is misleading; later split-specific prevalence must be measured separately. This milestone did not introduce a training loss or anomaly-score formula.

| Storage item | Measured/reported size |
|---|---:|
| Selected two CSVs | 199.62 MB |
| Selected CSVs, initial directory and answer archive | 201.21 MB |
| Compact selected-data feasibility example | 59.50 MB |
| Selected inputs plus compact example | 260.71 MB |
| Full r5.2 archive | 11.14 GB |
| All extracted contents | 40.18 GB |

MB/GB are decimal units. Budget 1 GB for selected-data preparation, plus model files/caches; full acquisition needs about 51.32 GB for archive plus extracted contents. The compact copy was a storage/readback experiment, **not M4's final prepared dataset, a training-size decision or a training-RAM estimate**. It retained fields/labels that M3 later separates or excludes from models.

## Verification and local use

The 26 October checks used streaming CSV and pandas parsers on complete session/device/file logs, exact answer-key joins, archive-header size/extracted-file hash checks, two independent prior-session calculations and compact-data readback. Email/web full event counts remain published figures; their complete logs were not scanned. No detector was trained. Temporary inspection data/scripts were not published as a reproducible pipeline; M4 subsequently supplies that implementation.

The [2.1 report](../data/02-1-Contents-and-Graph-Mapping.md) preserves the measurements and verification scope; [2.2](../data/02-2-Access-and-Selection.md) preserves official source/access references and selection comparisons. These are recorded findings, not newly repeated downloads or checks for this documentation update.

The agreed scope is local preprocessing, training and testing under CMU's recorded current CC BY 4.0 listing. An older bundled ExactData agreement also exists; publisher confirmation of supersession was not obtained. Keep data local, retain both notices and attribution, and revisit terms before uploads/distribution or a changed use. The recorded decision is not a claim of unrestricted rights. No hosted data processing is included.

## Remaining review and handoff

Project-owner approval closed both issues. The team still needs to record final milestone review, including the FusionITD graph/feature reuse note. Individual teammate reviewer names were not recorded.

M3 receives the selected streams, verified labels, feasible graph mapping, missing-data rules and local-use boundary. M3 defines scoring/splits/history/evaluation; M4 implements them. File activity is the preferred possible third relation, with email/web further possibilities, but extensions are later decisions. Whether explicit cross-relation learning helps remains for controlled model experiments.

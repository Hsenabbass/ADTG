# Milestone documentation standard

This is the team's standing format for every milestone. It applies to human authors and coding agents. Use simple, direct language and explain unfamiliar terms when they first appear.

## Three documents with different jobs

| Document | Purpose | What belongs there |
|---|---|---|
| Milestone plan in `Plan/Milestones/` | Organize the work. | Scope, dependencies, issue tasks, owners/reviewers, acceptance checks, status and next action. Link to evidence rather than copying detailed findings. |
| One detailed `.md` file for each issue in `docs/` | Preserve the technical record. | Method, decisions and reasons, formulas, implementation details, settings, commands, tests, results, limitations and review evidence. These files support deeper human review and future agent work. |
| One milestone report in `docs/milestones/` | Give the team one main human reference. | A self-contained, plain-language account of what the milestone established, with an issue summary, important methods/formulas/results, evidence, limits and handoff. Link to issue files for further detail. |

Keep existing issue-file locations when they already work. For new files use `NN-I-Short-Title.md` for issues and `NN-Short-Title.md` for the milestone report. Do not create a second report for the same issue or move files only to make the folders look uniform. Supporting function dictionaries and machine-readable verification records remain supporting material.

**Existing main-report exception:** M3's approved `docs/protocol/03-Main.md` already serves as its main report and authoritative study protocol. Keep that one file in place and link to it from the index; do not add a parallel M3 summary in `docs/milestones/`. M1, M2 and M4 use `docs/milestones/`. Source/code inspection prose belongs in the relevant issue file; JSON evidence and original papers are supporting evidence, not redundant reports.

## Detailed issue file

Each issue file should identify the issue, milestone, contributors, reviewer, update date and current status. Explain its goal and inputs, approach and important choices, formulas with defined symbols, relevant code/interfaces, reproducible settings and commands, checks and actual results, known limits and remaining work. Link aggregate evidence and local artifact instructions as appropriate.

Preserve original contributions and historical checks. Clearly mark older behavior when a repair changes it; identify the current behavior first. Do not make readers infer the current contract from conflicting historical sections.

## Main milestone report

Create the report while the milestone is active and update it through acceptance. A final report location does not imply final approval. Use the following order, combining short sections where useful:

1. **Status and goal:** update date, current verification/review state, goal in a few simple sentences, what the preceding milestone supplied and what this one adds.
2. **Issue summaries:** one short row or paragraph per issue describing the work, outcome and any pending acceptance, with a link to its detailed file.
3. **Method and key decisions:** explain the full workflow, important inputs/boundaries, settings and reasons needed to understand or reproduce the work. Distinguish settled decisions from later choices.
4. **Important formulas:** include formulas needed to understand the methods and reported measures; define every symbol and explain each in words. Link derivations, optional variants and long proofs in the issue files. A milestone with no formulas should say so rather than inventing them.
5. **Results and meaning:** give actual counts, settings, measured results and units, then explain what they mean. Distinguish examples from real runs, validation from held-out testing, and seed variation from confidence intervals. Retain poor or inconclusive findings.
6. **Verification and reproduction:** summarize checks and their evidence; link the run instructions, artifact locations and relevant code/environment versions. State what was independently reproduced and what was only checked automatically. Keep restricted data local.
7. **Limits, remaining reviews and handoff:** separate missing required work from work intentionally assigned to later milestones; name the next action and responsible role. Record reviewer identity/date/outcome when available; never invent acceptance.

The report must make sense without opening the plan or reading the conversation. Include significant decisions and findings, but leave file-by-file implementation notes and full test logs in issue files. Prefer a small table over repeated paragraphs when comparing methods or results.

## Keep the documents consistent

Whenever an issue changes a result, method or milestone status, update its detailed file and the affected part of the milestone report. Link the report from `docs/README.md` and its milestone plan; make it the first reading link for that milestone. The approved protocol remains authoritative for study rules, issue files hold technical evidence, and the report summarizes that evidence for review. Correct conflicting summaries rather than treating them as new protocol decisions.

Before finishing documentation work, check local links, formulas against the current method, result values against saved evidence, and review/status claims against recorded approval. Documentation-only edits need link and consistency checks, not another model-training run.

M1–M4 follow this structure. Apply it automatically to later milestones as they begin. Prefer updating an existing canonical document over adding another overview. Plans organize work; milestone reports explain outcomes; issue reports preserve details. Brief summaries and links across these levels are useful, but repeated full technical sections are not.

# Milestone documentation standard

This is the team's standing format for every milestone. It applies to human authors and coding agents. Use simple, direct language and explain unfamiliar terms when they first appear.

## Three documents with different jobs

| Document | Purpose | What belongs there |
|---|---|---|
| Milestone plan in `Plan/Milestones/` | Organize the work. | Scope, dependencies, issue tasks, owners/reviewers, acceptance checks, status and next action. Link to evidence rather than copying detailed findings. |
| One detailed `.md` file for each issue in `docs/` | Preserve the technical record. | Method, decisions and reasons, formulas, implementation details, settings, commands, tests, results, limitations and review evidence. These files support deeper human review and future agent work. |
| One milestone report in `docs/milestones/` | Give the team one main human reference. | A self-contained, plain-language account of what the milestone established, with an issue summary, important methods/formulas/results, evidence, limits and handoff. Link to issue files for further detail. |

Keep existing issue-file locations when they already work. For new files use `NN-I-Short-Title.md` for issues and `NN-Short-Title.md` for the milestone report. Do not create a second report for the same issue or move files only to make the folders look uniform. Supporting function dictionaries and machine-readable verification records remain supporting material.

All main milestone reports belong in `docs/milestones/`, with no location exceptions. M3's `03-Study-Design.md` is also the authoritative study protocol; its issue details stay in `docs/protocol/`. Keep one main report per milestone and update references when moving a report. Source/code inspection prose belongs in the relevant issue file; JSON evidence and original papers are supporting evidence, not redundant reports.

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

## Mathematical specification and evidence

Mathematical rigor is a standing project requirement, recorded by the project owner on 7 November 2026. It applies to definitions, algorithms, losses, sampling, statistical evaluation and taxonomy, so that claims can be checked and future extensions reasoned about. Clear notation and honest assumptions matter more than the number of theorems. Keep explanations readable in simple language.

### Required record

Keep the following with the method in its detailed issue file and summarize key results/limits in the main report. Do not create parallel proof reports for an issue.

1. Define objects, domains, dimensions, notation and available information. Distinguish random variables, observations, learned parameters and dynamic state; state missing/undefined cases.
2. State assumptions, the exact claim, scope and dependencies. Label definitions, proved conditional propositions, applicable cited results, implementation checks, empirical findings and unresolved hypotheses separately.
3. Supply a derivation/proof or precise applicable source for theoretical claims, checking source assumptions. Narrow unsupported claims explicitly. Intuition or successful tests alone cannot establish a universal theorem.
4. Specify core procedures in pseudocode: inputs/outputs, preconditions/postconditions, transitions and invariants. Justify claimed correctness and finite termination of retry/rejection procedures. State complexity assumptions for resource bounds.
5. Link the specification to implementation and targeted checks. State approximation, clipping, finite precision and tolerances where relevant; exact-arithmetic reasoning does not automatically certify numerical code.
6. Record a claim identifier, assumptions, statement, derivation/proof/source, code/test/experiment reference, limits and review status. These fields belong in each issue, not a duplicate project-wide ledger. Distinguish sketches from completed checked arguments and keep pending claims pending.

### Probability, statistics and taxonomy

- Define sampling support, conditioning, normalization, rejection/fallback behavior and randomization. Explain what outputs mean under the specified contrast task; a sigmoid is not automatically an attack probability.
- Define each statistic's estimand, population, aggregation and undefined cases. State uncertainty assumptions and limits, including temporal dependence, seed variation, selection and repeated development. Preserve M3's fixed metric/bootstrap rules; justify interpretation without asserting unestablished exact finite-sample coverage.
- Define taxonomy flags as predicates or operational criteria relative to specified history/reference behavior. Separate formal combinations, realizability, identifiability and empirical occurrence. Four binary flags give 16 patterns without establishing independent dimensions or occurrence of every pattern. Missing information is distinct from a negative flag. Implications/exclusions need assumptions and proof or appropriately scoped evidence; retain M3's full framework meanwhile.
- Use definitions over a finite relation set where appropriate. Future extensions must specify whether other-history is an aggregate, a selected relation or separate per-relation contexts, and which arguments still hold. This does not expand the initial experiment or promise extension guarantees.
- A probabilistic guarantee requires an exact event, probability space, quantifiers, assumptions and bound. Do not infer detection, calibration, optimization-convergence or causal guarantees from correct code, probes or favorable metrics.

### Timing and milestone use

Begin definitions, assumptions, pseudocode and proof obligations during design. Develop feasible derivations/correctness arguments and implementation checks with each component, before relying on its claimed properties. Integration reconciles the arguments and tests and resolves or narrows unsupported claims. Required core properties need justification before dependent runs; optional unproved theorems remain unclaimed future questions.

In M5, 5.1 sets the formal contract; 5.2–5.4 develop arguments alongside their components. **5.5 begins during 5.1 and runs throughout**, reviewing assumptions, taxonomy logic and evidence; its integrated audit precedes 5.6 acceptance. Proof writing is not postponed to issue 5.5 or the final report.

M6 carries this into fair comparisons and statistical interpretation before analysis freeze. M7 checks claim/evidence alignment and extension assumptions. M8 consolidates definitions, pseudocode and proofs in the paper and reproduces the implementation. M1–M4 keep their approved statuses: stronger documentation cannot relabel earlier tests as proofs or claim new independent verification. Record actual formal gaps when relying on earlier components and handle any genuine defect explicitly.

## Formula and layout conventions

Use GitHub's fenced math blocks for display equations: a fence labelled math, the unchanged LaTeX body, then the closing fence. Do not put dollar delimiters inside that fence. For inline expressions containing Markdown-sensitive braces, underscores or backslashes, use GitHub's dollar-plus-backtick delimiters. Use the LaTeX command \lt instead of a literal less-than sign in display expressions, because GitHub can interpret the latter as markup. Keep TeX row separators on separate source lines so cases remain readable. A direct LaTeX parser bypasses Markdown and cannot establish GitHub rendering correctness: also check the GitHub preview itself. Split long equations without changing their meaning. Separate metadata paragraphs. Preserve unavailable historical citation identifiers in comments rather than broken visible widgets. See [GitHub's supported math syntax](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions).

## Keep the documents consistent

Whenever an issue changes a result, method or milestone status, update its detailed file and the affected part of the milestone report. Link the report from `docs/README.md` and its milestone plan; make it the first reading link for that milestone. The approved protocol remains authoritative for study rules, issue files hold technical evidence, and the report summarizes that evidence for review. Correct conflicting summaries rather than treating them as new protocol decisions.

Before finishing documentation work, check local links, formulas against the current method, result values against saved evidence, and review/status claims against recorded approval. Documentation-only edits need link and consistency checks, not another model-training run.

M1–M4 follow this structure. Apply it automatically to later milestones as they begin. Prefer updating an existing canonical document over adding another overview. Plans organize work; milestone reports explain outcomes; issue reports preserve details. Brief summaries and links across these levels are useful, but repeated full technical sections are not.

## Required formula checks before publication

Run `python3 tools/check_docs.py --self-test` before committing documentation. Enable the repository hook once per checkout with `git config core.hooksPath .githooks`; it checks staged contents, and GitHub Actions checks pushes and pull requests. No extra Python packages are required.

Use `\mathrm{BCE}`, `\mathrm{ReLU}` and `\mathrm{latest}` for the named functions used here. GitHub rejected `\operatorname` on the published M5.1 page despite local MathJax accepting it. Escape every literal table pipe as `\|`, including within code or inline math. Keep the existing fenced-math and `\lt` conventions.

After source checks, visually inspect every new/changed equation in GitHub's file preview or published page. Error banners, raw TeX/dollar delimiters, missing rows or clipped expressions mean the rendering check failed. A local render or an unavailable/unrendered GitHub preview must never be recorded as successful GitHub verification. Fix the rendering before declaring publication complete. The checker catches known source failures; it cannot guarantee compatibility with future GitHub renderer changes.

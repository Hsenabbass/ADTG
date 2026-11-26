# 6.3 — Freeze and review

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #39](https://github.com/Hsenabbass/ADTG/issues/39)

**Updated:** 26 November 2026. **Status:** Revised plan for review. **Planning contributor:** Codex. **Independent reviewer:** Pending assignment. The study freeze follows accepted 6.1 and completed 6.2 selection.

## Goal and inputs

Turn the selected study into one executable, reviewed specification. Read the selected artifacts and ledger from [6.2](06-2-Validation-Tuning-and-Selection.md), assemble the freeze, then rehearse the held-out entry point using synthetic artifacts. A **freeze manifest** records the exact choices and artifact identities that 6.4 must use.

## Bind the execution and analysis

- Record the revision, clean execution source, local preparation and partition identities, preprocessing and checkpoint hashes per model and seed, model configuration, training membership, runtime environment and exact scoring recipe.
- Record the ordered comparisons, the primary pair and their shared setting, control eligibility and inference intervention, target coverage, native score directions, the practical-usefulness criterion and any approval required by dependent work.
- Record the evaluator, score and ranking conventions, daily K=50 tie handling, approved paired bootstrap configuration, undefined-case rules, required output schema and permitted failure recovery. Bind the full ledger and the reasons for selection.
- Require exact artifacts and a declared self-digest checked over the manifest content using an unambiguous serialization. Bind the review record to that exact digest and date. The reviewer checks content and provenance, then records explicit acceptance or returns issues to the relevant stage. Keep the review record and all data-bearing artifacts local.

## Rehearse before the holdout

The **held-out entry point** verifies the freeze, approval and selected artifacts before requesting any held-out events or evaluator annotations. A missing checksum or invalid approval is a failed precondition. The entry point accepts only the frozen study, and the scorer gets observations while the evaluator performs the annotation join after prediction validation. The draft 6.1A helper checks a supplied digest, and the raw loader has an explicit test-access flag. Verify the enforcement in the actual M6 entry point. Treat these checks as workflow integrity within that entry point. [Draft validator](../../src/eval/comparison_readiness.py) · [Split loaders](../../src/data/loaders.py)

```text
verify required manifest fields, exact content digest and recorded review acceptance
verify code, selected model and preprocessing artifacts and canonical split metadata
if any precondition fails:
    stop before requesting test events or test annotations
restore frozen artifacts in fresh scoring instances
allow the frozen evaluation workflow to request test observations
release evaluator annotations only for the frozen evaluation of saved predictions
```

**6.3-C1 · Conditional entry-point property.** If the entry point can request test data only after the precondition checks succeed, failing a check prevents a request through that entry point. This follows from the order of the branches. Verify the implementation through synthetic tests that observe whether the loader is called with missing or altered hashes, mismatched artifacts, incorrect selections or absent approval, and through an accepted synthetic end-to-end run. **Checks and review pending.**

Any required change before test access returns to the affected stage and produces a new accepted freeze before 6.4. After test access, retain the original freeze and result. New model choices prompted by held-out outcomes are exploratory. Any rerun under the freeze follows the declared failure rule and preserves earlier artifacts. **Done** requires a dated independent acceptance, verified synthetic access behavior, and a recipe executable without new choices.

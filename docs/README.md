# ADTG research records

Start with the [research prospectus](../Research%20Prospectus/paper.pdf) for the research question and roadmap. Use this index to find the experiment in progress and the evidence behind its design.

## Current work

The first r5.2 experiment tests whether earlier logon and device activity helps rank observed file events. The study record gives the evidence behind the source selection, the feature and evaluation contract, and the reproduction command. [File-context pilot and active baselines](File-Context.md#saved-baselines)

The [typed temporal graph pilot](Typed-TGN.md) compares learned endpoint memory with the saved logistic baseline on the same file events and daily review budget.

[Scoring-only graph grouping](TGN-Grouping.md) compares five group designs with the relative-count TGN at the same review budget. The [history retrieval follow-up](TGN-Grouping.md#group-guided-history-retrieval) compares five ways to select past incident events and a shared recent-history control.

[Two-hop role-peer retrieval](TGN-Grouping.md#two-hop-role-peer-retrieval) tests whether cohort guidance helps rank paths that reach beyond the target endpoints.

[Two-hop grouping extension](TGN-Grouping.md#two-hop-extension-to-four-grouping-methods) runs the same comparison for the other four grouping methods.

[Typed evidence and matched R training](Matched-R.md) verifies a shared relative-count evidence interface and an isolated cross-relation objective on the original file-target split. The [fixed checkpoint evaluation](Matched-R.md#label-free-checkpoint-training-and-detection-evaluation) reports detection at epochs 1, 5, and 10. The [R-on continuation](Matched-R.md#r-on-continuation-to-epoch-20) extends the same optimizer trajectory to epoch 20.

[Structural negative search and weighting](Matched-R.md#structural-negative-search-and-loss-weighting) audits feasible endpoint swaps and evaluates two paired ten-epoch training settings.

## Where to record future work

- Keep the broader research questions, candidate methods, and roadmap in the prospectus.
- Give each experiment one Markdown study record in this directory. Put its population, observation deadline, matched controls, fitting and evaluation settings, evidence, limitations, and review status in that record.
- Keep reproducible entry points in [tools](../tools/) and record their commands in the study that uses them.
- Follow the [local storage layout](../README.md#local-storage) for datasets, baseline bundles, and run outputs. Record input checksums and the code version alongside each run. Record the aggregate findings in the study record after review.

## Earlier milestone study

The approved session/device study remains in Git history. Its plan, protocol, source, and verification records are available in the [pre-migration tree](https://github.com/Hsenabbass/ADTG/tree/8a47dd4c251161e695247ebab30047881fc96395). The [repository review](../Research%20Prospectus/notes/repository-review.md) describes which parts informed the prospectus. The file-target pilots each record their own populations and budgets.

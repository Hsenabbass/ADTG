# 6.2 — Model development and fair selection

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #38](https://github.com/Hsenabbass/ADTG/issues/38)

**Updated:** 26 November 2026. **Status:** Planned. Execution awaits authorization. **Planning contributor:** Codex. **Execution and review:** Pending assignment and evidence.

## Goal and inputs

Start with the verified runner and cost measurements from [6.1](06-1-Comparison-Readiness.md). First, test a small set of changes to the proposed model and decide which graph design should enter final tuning. Then tune that design, the required controls and the classical baselines under the common rules. Hand the design decision, complete ledger and selected artifacts to 6.3. Earlier diagnostics inform planning and remain identifiable as prior development.

## Check the training pass count

Begin from the [owner-approved window and schedule](06-1-Comparison-Readiness.md#approved-starting-schedule-for-62). For the proposed graph model, the starting trial uses the same 100,000 training targets for both R arms, ten passes, and one full validation at pass ten. Use the existing training offsets `[912664, 1012664)` and all 391,196 validation events.

Before the main sweep, use the current graph settings to check whether training for fewer or more passes makes a meaningful difference. For each arm and each of the declared paired seeds, fit once through pass 15 and evaluate checkpoints 5, 10 and 15. With three seeds this means six fits and eighteen full-validation scoring runs. Use the [joint AP rule below](#select-one-common-operating-point-for-each-paired-comparison) and choose the shortest pass schedule within a prospectively agreed AP tolerance of the best joint score. Set that tolerance and the compute ceiling before opening the validation results. Charge all of these attempts to the cumulative ledger. The main sweep uses a common pass schedule with one validation per fit, subject to the predeclared checkpoint and matching rules for each comparison.

## Develop the proposed model before final tuning

Use the accepted one-hop model as the starting design and the reference for any proposed model change. **Model development** tests a hypothesis about how the graph detector should work. **Final tuning** chooses settings and checkpoints within the model designs entering the controlled study. A parameter such as history depth may serve either purpose. Testing whether older observations add useful evidence is a model-development experiment. Choosing a retained depth from a declared list for a fixed encoder is tuning.

| Candidate change | Question to answer |
|---|---|
| Retained history or count window | Do more past events per group, or counts over a longer span, help detection enough to justify their cost? Vary the retained event count and time window separately. The one-hop defaults are eight retained events per group and 24 hours for counts. |
| A bounded second hop | Does evidence from further graph neighbors add value beyond direct history? Define which paths are visible, how time and relation membership constrain a path, how duplicate paths are handled, and how the extra history preserves the intended R swap. Check causal retrieval and checkpoint replay before validation. |
| Encoder, aggregation or sampler changes | Does a different way to summarize history or sample R donors improve detection or increase usable R coverage? Specify one change and measure coverage by relation as well as ranking and cost. |

Before running a candidate, record its hypothesis, the single design change, the expected effect on available evidence, causal and control invariants, and the resource and performance criteria for advancing it. Start with synthetic correctness and training-only feasibility checks. For a quality check, compare the accepted design and the candidate on the canonical validation split. Run R-on and R-off for each design with matched seeds, training targets and checkpoint opportunities. Compare the R-on score across designs to assess whether the detector improved, and report the R-on minus R-off difference within each design to see how the usefulness of R changed. Use pooled AP and report relation results, coverage and fit/replay costs. These are development findings.

Plan these experiments in a bounded part of the cumulative budget before any validation scoring. Carry every fit cost and validation exposure, including rejected designs, into the allowances used for final tuning. Protect the required baseline and control tuning and the final evaluation. The advancement decision uses a predeclared AP target or quality tolerance and resource ceiling, with verified control feasibility. Keep the accepted one-hop primary pair by default. The owner can select a tested successor for both primary arms before final tuning if it meets the criteria and preserves the approved protocol. Record the reason and verify affected replay, matching, controls and baseline feature alignment. Changes to an approved M3 rule require its amendment process. Defer ideas that do not fit the study budget to M7.

## Declare the search before scoring validation

For final tuning, use short ordered candidate lists for the recorded design, the controls and the baselines. Include the starting settings for the design, using the accepted one-hop defaults where applicable. Consider a few changes to a shared setting with a clear reason, such as training target count, history retention, or optimizer schedule. A candidate specifies the exact chronological, whole-group training target membership or a deterministic label-independent rule for deriving it. State which observations provide replay and preprocessing. A separate fit evaluates each candidate for each required seed, and only declared checkpoint steps can participate in selection.

Start each classical search from its M4 configuration and give each model a meaningful opportunity to tune its own supported settings. EdgeBank can vary supported retention and score rules. Adapted MIDAS-R can vary tick width, decay and sketch size. Isolation Forest can vary tree and sample counts and documented feature choices. Resolve window matching against the graph model's actual count and elapsed inputs in 6.1. Record the scoring direction and fit population.

Use recorded seeds 42, 43 and 44 as the proposed common stochastic schedule. Each seed yields its own fitted run and per-checkpoint AP. Run deterministic methods once per setting and report unused opportunities. The same-relation and shuffled-training comparisons use matched configuration lists, training steps and tuning opportunities for their own comparator pairs. A shared artifact may serve more than one comparison when it has the exact same identity and the budget and exposure record shows which comparisons used it.

### Budget and stopping

Define a **configuration trial** as one method and candidate setting over its declared seeds and checkpoints. A fit or scoring attempt is one worker execution. A **checkpoint evaluation** is a scoring pass used to expose a frozen checkpoint to validation metrics. Track each separately. Reserve for failed attempts, planned retries and the frozen run before launching bulk work.

Use the same numerical allowance for validation-scored configuration trials and the same per-trial compute ceiling across required methods. Specify the cap's accounting unit and hardware, a worker time limit, checkpoint allowance, total attempt and resource limits, and memory/disk bounds. The cap must account for fits and every checkpoint replay and evaluation, including partial or failed work and retries. Matched arms have the same checkpoint opportunities. Classical methods with one fitted state per trial report their unused checkpoint allowance. Record actual costs and the scope of any overhead. The 6.1 measurements determine the numerical budgets.

Budget a whole matched candidate before dispatching its first arm. For example, one paired configuration at three seeds and two checkpoint passes means six fits and twelve scoring passes. Price the fits at the full scheduled training cap and include restoration, prefix replay, metrics and artifact writing for each scoring pass. This example counts planned work. Record actual resources separately and reserve a bounded margin for failure recovery.

Predeclare candidate and checkpoint priorities, fit/pass ceilings, and any retry or stopping rule. Begin with a fixed queue and fixed checkpoint cadence. The runner automates this queue and the selector, including repeated validation across seeds and checkpoints. If required work does not fit, revise the future schedule transparently before more validation or seek an M3 scope decision. Preserve all prior attempts. Training-only and synthetic mechanics checks carry their own costs and exposure status.

Repeated search over a finite validation set can overfit the selection criterion. Use the holdout once the work is frozen. Multiple sources of variation motivate recording the seeds and search schedule and preserving all results. Findings about compute-sensitive rankings in other tasks motivate capping and reporting tuning expenditure here. The exact candidate lists are an ADTG design choice. [Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) · [Bouthillier et al.](https://arxiv.org/abs/2103.03098) · [Lucic et al.](https://proceedings.neurips.cc/paper_files/paper/2018/file/e46de7e1bcaaced9a54f1e9d0d2f800d-Paper.pdf)

If a later study justifies broader search spaces, a seeded random generator can supply the candidate queue and preserve the same trial interface. Bergstra and Bengio motivate this option for spaces in which a few settings explain most performance variation. The initial ADTG study uses short explicit lists because the comparison factors are few and the full-validation budget needs to be predictable. [Bergstra and Bengio](https://jmlr.org/papers/v13/bergstra12a.html)

## Select one common operating point for each paired comparison

A **selection candidate** for the primary comparison is a shared configuration and checkpoint pass. Select a pair together so both arms reach the test with the same settings and pass. Let $c$ denote the shared configuration, $k$ the pass, and $S$ the recorded three-seed set. For each arm and seed, calculate pooled AP from that arm's predictions on the full validation split. Average those AP values with equal weight across arms and seeds:

```math
J(c,k)=
\frac{1}{2\lvert S\rvert}
\sum_{s\in S}
\left(\mathrm{AP}_{\mathrm{on},s}(c,k)+\mathrm{AP}_{\mathrm{off},s}(c,k)\right).
```

For example, if arm means are 0.12 and 0.08, the joint value is 0.10. If another candidate has means 0.15 and 0.03, its value is 0.09. The first ranks higher by joint AP. This example illustrates the selection rule. The paired R-on minus R-off gain remains the primary held-out statistic. Apply the same joint rule to matched control pairs, with their declared comparator and shared eligibility. Select each classical method independently by mean pooled validation AP across its required seeds, or single AP for a deterministic method.

An eligible selection candidate needs every required arm and seed, each with exact target coverage and defined AP. For exact ties, use the predeclared candidate priority, then earlier checkpoint step. Report all scores, costs and reasons for ineligibility. If a required comparison has no eligible candidate, report it as blocked.

```text
verify the accepted runner and the predeclared search specification
ingest and label prior trials and checkpoint exposures
execute the bounded development queue and validate every recorded artifact
for each comparison or baseline:
    form eligible candidates from complete arm and seed records
    rank by the declared pooled validation AP aggregate and tie rule
    select checkpoint hashes, or record that no candidate qualifies
return all attempts, selected artifacts and the reason for each selection
```

**6.2-C1 · Conditional selection property.** Given a nonempty finite eligible candidate set with finite joint AP and distinct candidate-priority/pass keys, sorting by descending AP and ascending priority and pass selects a unique maximum under that order. Exchanging the two arm labels leaves the sum unchanged. The rule gives the arms equal weight and preserves a common checkpoint schedule. It provides no estimate of how either arm would perform under independent optimization. Verify tie, missing seed, invalid score and unequal-checkpoint cases on synthetic records. **Review and checks pending.**

## Reconcile previous exposure and hand off

Start with the eleven [M4 workers](../../verification/issue44_verification.json), including the pilot mechanics, full-validation runs and deterministic repeat. Check exact code/configuration, manifest, preprocessing, population, predictions and metrics before allowing an earlier full-validation result into selection. Charge reused eligible configurations and checkpoint exposures under the declared rules. Keep the prior fit and any necessary rerun in the cumulative record.

Log the four one-hop exploratory fits and 15 checkpoint evaluations on the reused enriched sample, and any other prior validation exposure or diagnostic runs. Record model version, membership or population identifier, seed, checkpoint, validity and eligibility. The sample diagnostics apply to their enriched population. The 6.1 full-validation preflight adds fit and scoring cost but zero labeled metric exposures. Keep its mechanics records with the cumulative evidence. Account for full-validation exposure separately from mechanics and enriched-sample exposure. [Historical run record](06-1-Comparison-Readiness.md#inherited-development-evidence) · [One-hop diagnostics archive](../../verification/one_hop_mac_diagnostics.json)

Before final evaluation commitments, document the practical gain criterion, including the minimum AP gain worth interpreting alongside daily review yield and incremental cost. Record any instructor approval needed for dependent work. Hand 6.3 the design decision and supporting evidence, selected checkpoint and preprocessing hashes for each seed, the complete trial and resource ledger, exact candidate and selection rules, and open limitations. **Done** requires traceable valid selections for every required comparison or an explicit scope decision under M3.

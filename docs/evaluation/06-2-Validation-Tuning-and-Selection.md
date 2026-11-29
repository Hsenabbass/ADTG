# 6.2 — Model development and fair selection

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #38](https://github.com/Hsenabbass/ADTG/issues/38)

**Updated:** 28 November 2026. **Status:** Development comparisons verified locally. The original remains the reference pending team review.

## T–S–C model handoff

**Finding.** A familiar user and machine can interact at ordinary times while the *kind* of activity between them changes. Measuring that change produced the largest repeatable gain. Keep the original one-hop R-on detector as the reference, context plus relation change as the main event-recall candidate, and the addition of older timing as a challenger at 50 alerts per day. Independent review and the formal model freeze are pending.

| Seed 42, pass 10, 200K training observations | Hits at 50/day | Hits at 100/day | Incidents at 50/day |
|---|---:|---:|---:|
| Original | 77 | 105 | 25 |
| Five-slot review rule | 103 | 130 | 26 |
| Original + relation change | 206 | 236 | 27 |
| Context + relation change | 221 | 262 | 25 |
| Older timing + context + relation change | 226 | 265 | 27 |

These 20 complete weeks contained 1,136 labeled events from 37 incidents. Each May, July or September fit scored subsequent events in time order. On the three matched development fortnights plus the 20 weeks, adding timing moved top-50 hits from 298 to 299 and top-100 hits from 358 to 353. On the reserved November fortnight the original, original plus change and context plus change found the same four of 84 labels at 50. November had no all-three fit. Two hops, wider networks and 350K–500K training windows gave mixed results. Only 322 of the 1,136 labels appeared in *any* of the nine matched top-100 rankings. Of the 814 missed by all nine, 758 were device events. This limits what reordering those lists alone could recover. All results concern CERT r5.2 development data. [Coverage across nine rankings](../../verification/issue38_overnight/rank_coverage.csv) · [Timing comparison with matched gains, losses and incident coverage](../../verification/issue38_overnight/timing_joint_comparison.csv) · [All model and size comparisons](../../verification/issue38_overnight/all_models.csv) · [Dataset source and local-use scope](../data/02-2-Access-and-Selection.md)

**What to inspect in code.**

- **Relation change.** Estimate the pair's usual mix of event types over the 84 days ending 28 days before the event. Compare it with the preceding seven days using a fitted count distribution. Thin histories borrow information from both endpoints. Calibrate the count and neural scores on the fitting observations and rank by the stronger evidence. Swapping pair histories or using population averages erased most of the July and September gain. [Model and combination](../../src/models/relation_forecast.py)
- **Context.** Compare the actor's role and department with those of distinct recent users of the same resource. Train the joint scorer to distinguish plausible attribute swaps. **Older timing** adds the actor's past rhythm for the current relation, including times of day and gaps. Both use strictly earlier events. [Peer context](../../src/models/peer_context.py) · [Timing](../../src/models/temporal_rhythm.py) · [Neural model and fit](../../src/models/one_hop_training.py)

**Reproduce a comparison.** Install the [reference dependencies](../../requirements-reference.txt) and point the commands below at your own prepared CERT root. The example fits the original and contextual models on the July window, then evaluates context plus relation change at passes 5 and 10. Compare its top-50 hits with 26 and 29, respectively. For the timing challenger use arm `peer_exercise_timing`. Origins 1, 2 and 3 are May, July and September. [Exact fit plans](../../verification/issue38_overnight/plans) · [Split boundaries and membership hashes](../../verification/issue38_overnight/split_lock.json) · [Forward evaluation dates](../../verification/issue38_overnight/forward_gap_lock.json) · [Multi-Expert RS-Mem-CTDG Candidate](06-2-RS-Mem-CTDG-Candidate.md)

```sh
export ADTG_PREPARED_ROOT="/path/to/prepared_m4_41_v2"
python -m tools.overnight_study team_review --origins 2 --arms base peer_exercise
python -m tools.overnight_joint 2 200 --arm peer_exercise
```

Read `verification/issue38_overnight/joint_f2_200_peer_exercise_s42.json` locally. To replay the 20 weeks, repeat the fit and joint scoring for each of the three origins, run `python -m tools.overnight_shift_confidence ORIGIN 200 --arm peer_exercise` for each, then `python -m tools.overnight_forward --arm peer_exercise`. The latter checks the original fortnight's scores before measuring later weeks. The [calibration](../../tools/calibrate_joint_forecast.py) and [scoring](../../tools/apply_joint_forecast.py) commands also work directly with shared-runner artifacts. Keep event-level outputs and checkpoints local.


## Goal and inputs

Start with the verified runner and cost measurements from [6.1](06-1-Comparison-Readiness.md). First compare the unchanged R-on detector and EdgeBank across three fixed periods within canonical training. Use their results to choose a bounded set of R-on design and tuning trials, check the finalists as matched pairs, and check the pass count on the selected design. Use the canonical full-scale split for formal tuning of the graph model, controls and classical baselines. Hand the design decision, complete ledger and selected artifacts to 6.3. Earlier diagnostics inform planning and remain identifiable as prior development.

## Fix the split for each training size

For 100K development, fit each model afresh on 100,000 consecutive observations and score the roughly 20,000 observations immediately afterward. Repeat at three fixed points in canonical training. Every model uses identical targets and replay history within each period. Full-scale selection uses all 1,825,644 canonical training rows and the separate 391,196-row validation partition. The canonical test stays reserved for the reviewed freeze.

| 2010 period | Fit dates | Validation dates | Fit start / validation start / exclusive end in canonical training | Validation events |
|---|---|---|---|---:|
| April | Apr 1–21 | Apr 21–23 | 456432 / 556432 / 576434 | 20,002 |
| July, previously inspected | Jun 25–Jul 15 | Jul 15–20 | 912664 / 1012664 / 1032670 | 20,006 |
| October | Sep 21–Oct 11 | Oct 11–14 | 1369256 / 1469256 / 1489265 | 20,009 |

**How the dates were chosen.** Preserve the original July membership. For each new period, start at one quarter or three quarters of the canonical training row count, rounded down. Move forward to the first row where both the start and the row exactly 100,000 later begin new timestamp groups. From that validation start, take 20,000 events and extend to the end of the final timestamp group. This gives equal fit sizes, distinct validation periods, and intact simultaneous events. The offsets above are zero-based. Only the training timestamp column was read to set them. The label and incident counts for April and October are unknown. Their differing calendar durations reflect event volume.

For another training size, declare the time or count rule, all periods, and the treatment of timestamp ties before inspecting labels. Compare methods within identical memberships. Several time origins exercise different periods of activity, while shared seeds measure fit variation on each period. These three periods are development samples from one synthetic organization. [Cerqueira et al.](https://arxiv.org/abs/1905.11744) · [Bouthillier et al.](https://arxiv.org/abs/2103.03098)

### Read-only audit of the original July split

The proposed boundary was derived from chronology and row count. The audit joined the canonical training observations and answer key by exact ordered event IDs, then counted coverage on the two fixed ranges. It used the answer key to assess label support.

| Measure | 100K fit window | 20,006-event validation block |
|---|---:|---:|
| Calendar days represented | 21 | 6, including two partial boundary days |
| Session / device events | 67,869 / 32,131 | 13,812 / 6,194 |
| Device share | 32.1% | 31.0% |
| Users / computers | 1,945 / 1,949 | 1,935 / 1,937 |
| Labeled events | 26 (0.026%) | 24 (0.120%) |
| Labeled session / device events | 14 / 12 | 12 / 12 |
| Incidents / scenario types | 4 / 2 | 4 / 2 |
| Days with labeled events | 5 | 4 |

All four actions appear in both ranges. All validation users and computers, and 2,052 of its 2,752 distinct user–computer pairs, appear in the fit window. One labeled incident spans both windows. The event mix and endpoint coverage support a comparison of nearby activity. Label prevalence is higher in the validation block. Four incidents across six calendar days provide limited evidence for close differences in AP or daily top-50 yield. July contributes one of the three development comparisons. Formal selection takes place at full scale.

## Run every trial through the shared pipeline

### First comparison and budget

Run the unchanged one-hop R-on model for seeds 42, 43 and 44, ten passes each and one validation after pass ten. Compare with the M4 EdgeBank configuration once per period. It scores an unseen user–computer pair as one and a previously observed pair as zero, using all available past observations. Report the protocol’s deterministic daily top 50 and its expected random-tie yield because this binary score produces many ties. This comparison establishes how the two reference methods behave before testing any change to the graph model.

| Executable plan | New fits and scoring jobs | Worker attempts including retry slots |
|---|---|---:|
| [April](../../verification/issue38_reference_april_plan.json) | Three R-on fits and one EdgeBank fit, each scored once | 10 |
| [July](../../verification/issue38_reference_july_plan.json) | One EdgeBank fit and score. Reuse the three recorded July R-on fits and their scores. | 4 |
| [October](../../verification/issue38_reference_october_plan.json) | Three R-on fits and one EdgeBank fit, each scored once | 10 |

Use a separate output directory per plan. The new work totals nine fits and nine scoring jobs, with six extra worker attempts across the plans. Each attempt reserves up to 600 seconds, for at most four additional reserved worker-hours. Each job allows two attempts within the period budget. Each configuration has the same 4,800-second per-period ceiling, subject to the study limit. Workers use four CPU threads, an 8,192 MiB memory limit, a 512 MiB new-output limit and at least 15,360 MiB free disk. These are ceilings. The existing July runs used 15.4 worker-minutes and remain charged once in the cumulative ledger.

Before using the July scores, reconcile their saved artifact hashes, model and evaluator settings, ordered fit/validation/replay memberships and preprocessing against the new comparison. The new split registrations extend the registry. A code hash change must be explained by reviewing the source difference against the recorded July revision. If equivalence or required artifacts cannot be established, pause the comparison and record the cost of a proposed rerun before scheduling it. Keep July identified as previously inspected.

**How to read the comparison.** For each period, report validation days (including partial days), class prevalence, distinct incidents, per-seed pooled AP, events found out of labeled events and reviewed alerts, incidents found out of represented incidents, and resource use. For the deterministic reference, compare its single AP with each graph seed on the same period. Average those paired differences within the period. Show the individual periods before any equal-period mean. Each period has its own daily review denominator. Keep zero-positive periods in the report with undefined AP, event recall and incident coverage, and report their review volume. A missing or invalid worker blocks the comparison until resolved. A completed zero-positive period remains in place. Label counts, including shared incidents across periods, limit interpretation.

**Decision before model changes.** Review which periods, relations or types of history account for missed labeled events and whether EdgeBank recovers them. Use this to declare a short list of hypotheses, settings, trial ceilings and a practical gain and cost criterion before scoring challengers. The baseline comparison itself selects no winner for deployment. For later screening, compare each challenger to the original R-on model seed by seed. Require a positive equal-period mean AP difference, positive seed-mean differences in at least two periods with defined AP, and the predeclared practical gain and cost criteria to advance. If fewer than two periods support AP, report the screen as inconclusive and retain the original design. Keep every period and exposure. These are development decisions. Formal model selection still uses the M3 full-scale protocol.

Use the [shared study runner](../../src/eval/study.py) for every experimental fit or scoring run, including exploratory model changes, feasibility checks, and tuning. Add or extend a model adapter when a candidate needs different fitting, checkpoint restoration, or scoring logic. Declare candidate settings, seed, checkpoints and resource limits in the study specification.

The original [July R-on plan](../../verification/issue38_r_on_100k_plan.json) selects `train_100k` in the full dataset namespace. The [split loader](../../src/eval/study_splits.py) projects the fit and validation windows from canonical training. It preserves the original event IDs and assigns the earlier training prefix to replay alongside warmup. Only the 100,000 fit rows are passed to the adapters as training. Context vocabularies are rebuilt from those rows, with separate codes for missing and unseen categories. Causal counts and elapsed fields keep their original earlier-observation semantics. The runner records fit, replay and validation membership digests in the study manifest and checks them before use.

Use `canonical` or omit `split` for the canonical full-scale fit and validation. In labeled full-dataset validation, the runner requires all fit targets for the selected split. The earlier 100K-with-full-validation specification below is preserved as historical provenance.

The score worker restores frozen weights, replays warmup and all earlier observations up to the chosen validation block, and scores complete timestamp groups. The evaluator loads annotations for the exact scored IDs after saving predictions. Unlabeled preflight uses the same split routing. Keep every attempt and artifact in the cumulative ledger.

Split checks on synthetic fixtures covered fit, replay and evaluator roles, category isolation, incorrect membership, indivisible timestamp groups, and the canonical path. Read-only checks on the local CERT preparation verified the exact 100,000 and 20,006 memberships, the 24 aligned validation labels, and the 1,825,644 and 391,196 canonical counts. Those checks and results cover the July split. On 26 November the runner and one-hop control suites passed all 13 tests. A separate read of the canonical training timestamps and event IDs reproduced the April and October quarter-position boundaries, matched all three registered fit and validation memberships, and confirmed strict replay/fit/validation timestamp boundaries. All three plans normalized. The July replay, fit and validation digests, preprocessing and preparation identities, normalized R-on settings and all six saved jobs’ artifact hashes matched. Source review found only the two added split entries and explanatory comments. The original July results qualify for reuse.

## Develop the proposed model before final tuning

Use the accepted one-hop model as the starting design and the reference for any proposed model change. **Model development** tests a hypothesis about how the graph detector should work. **Final tuning** chooses settings and checkpoints within the model designs entering the controlled study. A parameter such as history depth may serve either purpose. Testing whether older observations add useful evidence is a model-development experiment. Choosing a retained depth from a declared list for a fixed encoder is tuning.

| Candidate change | Question to answer |
|---|---|
| Retained history or count window | Do more past events per group, or counts over a longer span, help detection enough to justify their cost? Vary the retained event count and time window separately. The one-hop defaults are eight retained events per group and 24 hours for counts. |
| A bounded second hop | Does evidence from further graph neighbors add value beyond direct history? Define which paths are visible, how time and relation membership constrain a path, how duplicate paths are handled, and how the extra history preserves the intended R swap. Check causal retrieval and checkpoint replay before validation. |
| Encoder, aggregation or sampler changes | Does a different way to summarize history or sample R donors improve detection or increase usable R coverage? Specify one change and measure coverage by relation as well as ranking and cost. |

Before running a candidate, record its hypothesis, the single design change, affected causal and control checks, and the performance and cost criteria for advancing it. Use synthetic correctness and label-free feasibility checks before labeled scoring. Declare the development budget and candidate list in advance.

1. **Screen candidates with R-on.** After the reference comparison, run each declared candidate on all three periods with the same seeds, ten passes and a single score at pass ten. Consider retained history and learning rate separately. A bounded second hop needs a specific failure it could address and a cost estimate. Use the comparison and advancement rule above.
2. **Check finalists with both R arms.** Keep the accepted one-hop design as reference and advance at most one qualifying challenger. Check both R arms on each period with matched settings, seeds, training steps and genuine scoring inputs. Record R-on performance across designs and the within-design R-on minus R-off difference by period. Reuse eligible artifacts only after establishing identity. Verify affected replay, matching, controls and baseline feature alignment before advancing a successor.

Carry every fit cost and validation exposure into the cumulative budget. Protect the required baseline and control tuning and the final evaluation. Keep the accepted one-hop design as the default. The owner can advance a verified successor for both primary arms under the declared performance, cost and control criteria. Record the reason for the choice. Changes to an approved M3 rule require its amendment process. Defer ideas that exceed the study budget to M7.

### R-on reference on the 100K development split

The owner authorized the current one-hop R-on model with the [fixed 100K plan](../../verification/issue38_r_on_100k_plan.json) before model-change trials. All six workers completed on their first attempts. Each fit used ten passes, with one validation at pass ten. All three score tables covered all 20,006 ordered validation events, including 24 labeled events across four incidents. The daily budget of 50 across both relations selected 300 events over six calendar days, including two partial days.

| Seed | Pooled AP | Session AP | Device AP | Positives in the daily top 50 | Incidents in the daily top 50 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.06648 | 0.03258 | 0.10155 | 5 / 24 | 4 / 4 |
| 43 | 0.03584 | 0.10247 | 0.03293 | 6 / 24 | 3 / 4 |
| 44 | 0.07356 | 0.13161 | 0.06425 | 8 / 24 | 4 / 4 |

Mean pooled AP was **0.05863** and sample standard deviation across seeds was **0.02005**. The spread describes three fits on the same validation rows. Use these seed-paired records to compare later R-on candidates on this split. The block's four incidents limit what close scores can establish.

Fit workers took 286.8–287.8 seconds each and score workers took 19.8–20.2 seconds each, including evaluation. The recorded attempts cost 15.4 worker minutes. Peak sampled process RSS was 2.64 GB. Charge one configuration, three fits and three labeled checkpoint evaluations to screening. A separate read of the saved artifacts verified exact ordered membership and file hashes and recomputed pooled AP, relation AP, and the daily top-50 yield. [Verification record](../../verification/issue38_r_on_100k_verification.json)

## Check the training pass count

After selecting the design, use its matched R-on and R-off versions to check the starting schedule on all three 100K periods. Within each period and for each arm and seed, fit once through pass 15 and score checkpoints 5, 10 and 15 on its fixed validation block. This schedules eighteen fits and fifty-four development score runs before any eligible reuse. Average the within-period joint scores with equal weight across periods with defined AP and disclose the contributing periods. Require at least two such periods to make a development choice. For the within-period computation use the [joint AP rule below](#select-one-common-operating-point-for-each-paired-comparison). Choose the shortest pass schedule within the declared AP tolerance of the best joint score. Declare the tolerance and resource ceiling before scoring. Charge all of these attempts to the cumulative ledger. Carry the chosen pass into full-scale planning as a starting schedule. Full-scale checkpoint opportunities and budgets are declared separately and shared by both arms.

## Declare the search before scoring validation

For final tuning, fit on the canonical full-scale training partition and score the canonical 391,196 validation rows. Use short ordered candidate lists for the recorded design, the controls and the baselines. Include the starting settings for the design, using the accepted one-hop defaults where applicable. Consider a few changes to a shared setting with a clear reason, such as training target count, history retention, or optimizer schedule. A candidate specifies the exact chronological, whole-group training target membership or a deterministic label-independent rule for deriving it. State which observations provide replay and preprocessing. A separate fit evaluates each candidate for each required seed, and only declared checkpoint steps can participate in selection.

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

A **selection candidate** for the primary comparison is a shared configuration and checkpoint pass. Select a pair together so both arms reach the test with the same settings and pass. Let $c$ denote the shared configuration, $k$ the pass, and $S$ the recorded three-seed set. For each arm and seed, calculate pooled AP from that arm's predictions on the fixed validation split for the current training size. Use the canonical validation split for formal selection. Average those AP values with equal weight across arms and seeds:

```math
J(c,k)=
\frac{1}{2\lvert S\rvert}
\sum_{s\in S}
\left(\mathrm{AP}_{\mathrm{on},s}(c,k)+\mathrm{AP}_{\mathrm{off},s}(c,k)\right).
```

For example, if arm means are 0.12 and 0.08, the joint value is 0.10. If another candidate has means 0.15 and 0.03, its value is 0.09. The first ranks higher by joint AP. This example illustrates the selection rule. The paired R-on minus R-off gain remains the primary held-out statistic. Apply the same joint rule to matched control pairs, with their declared comparator and shared eligibility. Select each classical method independently by mean pooled validation AP across its required seeds, or single AP for a deterministic method.

An eligible selection candidate needs every required arm and seed, each with exact target coverage and defined AP. For exact ties, use the predeclared candidate priority, then earlier checkpoint step. Report all scores, costs and reasons for ineligibility. If a required comparison has no eligible candidate, report it as blocked.

```text
verify the shared runner and the declared split manifest for each training size
ingest and label prior trials and checkpoint exposures
compare the unchanged R-on model and EdgeBank in April, July and October
screen declared R-on changes across those same periods
verify finalists with matched R-on and R-off fits within each period
select the graph design and check passes 5, 10, and 15 for both arms
run the full-scale tuning queue and verify the recorded artifacts
for each comparison or baseline:
    form eligible candidates from complete arm and seed records
    rank by the declared pooled validation AP aggregate and tie rule
    select checkpoint hashes, or record that no candidate qualifies
return all attempts, selected artifacts and the reason for each selection
```

**6.2-C1 · Conditional selection property.** Given a nonempty finite eligible candidate set with finite joint AP and distinct candidate-priority/pass keys, sorting by descending AP and ascending priority and pass selects a unique maximum under that order. Exchanging the two arm labels leaves the sum unchanged. The rule gives the arms equal weight and preserves a common checkpoint schedule. It provides no estimate of how either arm would perform under independent optimization. Verify tie, missing seed, invalid score and unequal-checkpoint cases on synthetic records. **Review and checks pending.**

## Reconcile previous exposure and hand off

The initial 6.2 baseline used the 100K fit window with the full 391,196-event validation population under the [original recorded specification](../../verification/issue38_r_on_baseline_plan.json). At pass ten, seed 42 completed with pooled AP 0.02783 and seed 43 with AP 0.03661. The owner stopped the study during seed 44's fit. Retain both completed fits and score runs and the third fit's interrupted reservation. Charge the results as prior full-validation exposures. They are outside the revised 100K and full-scale selection comparisons. The local study records are under `local_outputs/m6_62_r_on_baseline_2026-11-26/`.

Start with the eleven [M4 workers](../../verification/issue44_verification.json), including the pilot mechanics, full-validation runs and deterministic repeat. Check exact code/configuration, manifest, preprocessing, population, predictions and metrics before allowing an earlier full-validation result into selection. Charge reused eligible configurations and checkpoint exposures under the declared rules. Keep the prior fit and any necessary rerun in the cumulative record.

Log the four one-hop exploratory fits and 15 checkpoint evaluations on the reused enriched sample, and any other prior validation exposure or diagnostic runs. Record model version, membership or population identifier, seed, checkpoint, validity and eligibility. The sample diagnostics apply to their enriched population. The 6.1 full-validation preflight adds fit and scoring cost but zero labeled metric exposures. Keep its mechanics records with the cumulative evidence. Account for full-validation exposure separately from mechanics and enriched-sample exposure. [Historical run record](06-1-Comparison-Readiness.md#inherited-development-evidence) · [One-hop diagnostics archive](../../verification/one_hop_mac_diagnostics.json)

Before final evaluation commitments, document the practical gain criterion, including the minimum AP gain worth interpreting alongside daily review yield and incremental cost. Record any instructor approval needed for dependent work. Hand 6.3 the design decision and supporting evidence, selected checkpoint and preprocessing hashes for each seed, the complete trial and resource ledger, exact candidate and selection rules, and open limitations. **Done** requires traceable valid selections for every required comparison or an explicit scope decision under M3.

# M3 — Model development and refinement

Updated December 4, 2026. Development is underway and the model freeze is pending. The first combination experiments compare a preprocessing-only review queue, bounded promotions from other models, and a temporary TGN fallback after an observer restart. The goal is stronger coverage on a shared review queue across event types, with a reproducible account of which components contribute. [Execution plan](../../Plan/Milestones/03-Model-Development.md) · [M2 report](02-Component-Exploration.md)

Use the standalone 32-neighbor validator as the CERT default and baseline for new datasets. The four-cue and joint-neighbor candidates remain under M2.3 evaluation. [M2.3 validator decision](../exploration/02-3-Validator.md#m3-handoff)

## Assemble and refine the model

Start from a reproducible base. For each proposed addition, name the failure it addresses and the result that would justify retaining it. Add components in stages and compare promising combinations on the same development populations. Use ablations to test what happens when each retained component is removed. Keep R-on and R-off as paired versions of the chosen architecture, including the same evidence interface and validator settings.

Use the competitors' successful cases to diagnose complementary strengths at equal individual budgets. Track case recall and event precision at 50 alerts per day, pooled average precision, per-relation performance, and computational cost. The M1 selection criterion governs model choice. Record the search budget, all evaluated settings, checkpoint selection, and why the chosen combination earned the next test.

## Component combination experiments

### How an event can move

Use the temporal and context 32-neighbor score as the initial CERT ranking. Every comparison has 50 alerts per source day and the same eligible events. The new policies use available evidence at day close. Fitting and calibration precede scoring. The evaluator joins the annotations after freezing every full ranking in a comparison. [Policy and evaluator](../../tools/m3_component_combinations.py)

- **Agreement on a source and relation.** Fit the same eight-centroid transition model at seeds 42, 43 and 44. Each fit nominates ten events. A source and relation need votes from at least two fits. Repeated nominations within one fit count once. Among its nominated events, take the highest-neighbor event as the representative. Reserve up to ten representatives, prioritizing vote count and then neighbor rank. The neighbor fills unused slots. This tests whether different fits can identify the same endpoint even when they select different events. The seeds share data and provide a stability check.
- **Corroboration near the cutoff.** Consider original neighbor ranks 51–100. Promote at most five events whose secondary score reaches the top 1% tail threshold and which are outside the current 50. Fill those places at the bottom of the queue. The original top 45 in the current ranking remain protected. The forest score averages the relation-calibrated temporal and context forest scores on a negative log-tail scale. The threshold applies to this average. Compare each secondary model with a control that promotes the same number per day and relation using neighbor order alone.
- **TGN fallback when history is thin.** Compare the ordinary and cross-relation TGN heads, fixed blends and bounded promotions. A support-weighted blend gives the calibrated TGN up to half the score. Its weight rises with prior active dates at both endpoints and falls as the exact typed pair gains history. Let $e$ be the smaller of the source and target active-date counts for this relation, and $p$ the exact typed pair count in active dates. The TGN weight is $0.5\min(1,e/7)\,7/(7+p)$. All counts exclude the focal date. For endpoints active on at least seven previous dates, the TGN gets half the weight for a new pair and a quarter for a pair seen on seven dates. A simpler restart rule gives binary R-on half the weight in the first scoring week and returns to the neighbor in week two.

The full-fit TGN crossings use the recorded ordinary R-off, binary R-on, paired R and anchored conditional R heads at three initializations. Three R-on heads also have matched seed-42 checkpoints fitted before the seven-day validator reference. The structural pair-share and graph-affinity probes use the same 1% threshold, require at least 100 usable calibration rows for the relation, and abstain on missing values. Pair share made zero promotions on the three standard weeks. Graph affinity added two hits to the endpoint-agreement queue, from 99 to 101. These exploratory results give little reason to require both clues before promotion. [Training provenance](../exploration/02-2-Self-Supervised-Training.md#m3-training-handoff)

### CERT queue results

Each cell reports distinct cases reached and labeled events hit. The four columns rank 146,853, 1,405,060, 92,806 and 130,841 events respectively. Cases are counted once within each column. The 21 standard dates and 203 previously examined dates informed the design. The March and April policies used the same thresholds and seeds. March uses the first seven dates of the existing training study's validation stream for validator reference, followed by the remaining 14 dates, including the partial final date. April covers the next 21 complete dates, starting April 5, 2011. The weekly validator refresh uses four days for fitting and three for calibration. April's R-on and R-off controls use the recorded training recipes with seven warmup days and 21 fitting days before the reference week.

| Policy | Standard (22 cases, 268 events labeled) | Earlier dates (48 cases, 2,123 events labeled) | March (18 cases, 237 events labeled) | April (13 cases, 389 events labeled) |
| --- | ---: | ---: | ---: | ---: |
| Neighbor | 13 / 101 | 27 / 582 | 15 / 73 | 10 / 92 |
| Neighbor + single centroid review | 13 / 92 | 34 / 559 | 14 / 56 | 9 / 84 |
| Neighbor + endpoint agreement | 14 / 99 | 32 / 581 | 15 / 63 | 11 / 89 |
| Neighbor + forest promotions | 12 / 100 | 27 / 599 | 16 / 81 | 10 / 113 |
| Neighbor + endpoint agreement + forest promotions | 14 / 98 | 32 / 592 | 16 / 78 | 11 / 109 |

On the 203 dates, exact-event agreement reached 31 cases and 578 hits. Two-fit agreement on source and relation reached 32 and 581, gained five cases and lost none relative to the neighbor. A single fit with the same daily nomination count reached 29 and 578. Voting on marginal profile frequency reached 27 and 559. The graph costs three profile fits per refresh. Its case advantage varies with the population.

The temporal and context forests added 11 hits to the agreement queue on those 203 dates. Matching their daily promotion counts by relation and choosing by neighbor order already added seven of those hits. On the March comparison the forest promotions raised the agreement queue from 15 cases and 63 hits to 16 and 78. The matched allocation reached 15 and 66. On the standard weeks the same promotion rule reduced hits from 99 to 98. An extreme secondary score can justify a bounded comparison, but its value depends on which events it displaces.

Requiring a TGN to endorse a promotion has weak support. On the standard weeks, combining endpoint agreement with a near miss endorsed by both the forest and held-reference anchored R reached 14 cases and 101 events. On March those same components reached 15 and 62. Allowing the forest to endorse the near miss on its own reached 16 and 78 in March. The March paired R, anchored R, binary R and ordinary R-off near-miss policies each reached the original neighbor's 15 cases and reduced its event-hit count. Keep those objectives for testing what the TGN learns; the comparison here measures their incremental value in the review queue.

On April 5–25, the combined policy reached 11 of 13 cases and 109 of 389 labeled events in 1,050 alerts. The neighbor reached 10 and 92. Endpoint agreement alone reached 11 and 89. Keeping the forest’s daily promotion counts and relation allocation but choosing the near misses by neighbor order reached 11 and 90. Full daily-rank average precision was 4.02% for the combined policy and 5.02% for the neighbor. For event yield alone, the neighbor with forest promotions reached 10 cases and 113 events at 5.20% AP. Adding the forest to endpoint agreement replaced 41 of the 1,050 April alerts. Its 21 incoming labeled events came from seven cases and included 19 file events and two logons. One displaced event was labeled. In March all 19 incoming hits were file events. File activity accounts for much of the observed gain.

The restart comparison covers three four-week trajectories with 578,460 events, 39 distinct cases and 4,200 slots per policy. These dates overlap earlier CERT development comparisons. After a full restart, the neighbor reached 19 cases and 185 events. Blending with binary R-on only in the first scoring week reached the same 19 and hit 211. Gradually reducing its weight over the first two scoring weeks also gave 19 and 211. The support-weighted blend reached 20 and 193. With mature history it moved from the warm neighbor's 23 and 351 to 24 and 323. The restart benefit was specific to the observation history and the chosen metric. [Observer replay and controls](../../tools/m2_validator_observer_recovery.py)

### Native dataset subsets

The native comparison uses the chronological first half of each pinned test stream, including the full midpoint timestamp. Every subset spans one source day. Each model scores the same rows with a budget of 50 edge or event alerts. The three heads are the standalone neighbor, the standalone centroid transition score, and the CERT-style review that reserves ten places for the transition score and fills the rest by neighbor rank. SPEDIA and THEIA use event labels. ATLAS assigns each incident node its highest edge score and counts cases with a labeled node touched by an alert. The earlier neighbor replay reproduced every daily subset rank on all three datasets. [Subset runner and evaluation](../../tools/m3_validator_subsets.py)

| Native subset, seed 42 | Eligible positives | Neighbor hits / AUROC | Centroid alone hits / AUROC | Ten-slot review hits / AUROC |
| --- | --- | ---: | ---: | ---: |
| SPEDIA, 5,420 events | 5,251 events | 41 / 53.07% | 45 / 27.15% | 41 / 53.09% |
| THEIA, 672,513 events | 104 events | 0 / 65.19% | 0 / 64.30% | 0 / 65.19% |
| ATLAS, 376,291 edges and 96,320 incident nodes | 8 nodes in 3 cases | 0 / 86.77% | 1 / 96.29% | 0 / 86.76% |

The hit column counts labeled events for SPEDIA and THEIA and distinct labeled nodes for ATLAS. On SPEDIA a uniform draw would hit 48.44 of 50 events in expectation. Only 171 subset events concern agents seen in fitting, and just two of those were labeled. On ATLAS the standalone centroid reached one of three eligible cases at seed 42. The neighbor spent all 50 slots on file-close events. Applying the centroid's within-operation ordering to those same 50 file-close slots also reached one case. Giving operations equal turns with the neighbor also reached one case. On THEIA, giving operations equal turns with the standalone centroid reached one event at seed 42. These one-day probes measure conditional transfer to the subset. [Allocation controls](../../tools/m2_validator_allocation.py)

On the identical subsets at centroid seeds 42, 43 and 44, standalone centroid hit counts were 45 / 48 / 45 on SPEDIA, 0 / 0 / 0 on THEIA and 1 / 0 / 0 labeled nodes on ATLAS. The ten-slot review hit 41 / 41 / 40 on SPEDIA and zero at every seed on the other two datasets. The one ATLAS case failed to recur in either repeat. These subset runs gave little support for transferring the centroid review to a new dataset.

### Reproduction

Run in the M1 environment from the repository root. The inputs are the frozen M2 references described in the [validator record](../exploration/02-3-Validator.md#reproduction). Use fresh output directories. The measured CERT runs are under `runs/m3-complement-{locked,cold,warm}-v1` and `runs/m3-complement-{short,march,april}-v2`. The seed-42 native runs are `runs/m3-subset-spedia-v2`, `runs/m3-subset-theia-v1` and `runs/m3-subset-atlas-v1`. Repeats use `runs/m3-subset-{dataset}-seed{43,44}-v1`. Each directory contains the frozen population and ranking metadata and a `results.json` with aggregate metrics.

```sh
for population in short locked cold warm march april; do
  python tools/m3_component_combinations.py "$population" --output "runs/m3-complement-$population-repeat"
done
for dataset in spedia theia atlas; do
  for seed in 42 43 44; do
    python tools/m3_validator_subsets.py "$dataset" --seed "$seed" --output "runs/m3-subset-$dataset-$seed-repeat"
  done
  python tools/m3_validator_subsets.py "$dataset" --output "runs/m3-subset-$dataset-42-repeat" --allocation
done
```

## Verify and freeze

Verify history cutoffs, fitting data isolation, matched R inputs and training settings, checkpoint replay, and shared evaluator coverage. Record the precise architecture, feature and loss definitions, settings, commands, and checks once selected. Freeze the finalist, paired R variants, and competitor configurations together with the benchmark protocol. The freeze identifies data and checkpoint versions as well as metrics and rerun rules. Implementation, independent reproduction, and freeze approval are pending. [M4 report](04-Benchmarking-and-Paper.md)

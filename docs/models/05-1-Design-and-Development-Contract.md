# 5.1 — Model design and development contract

[Issue #31](https://github.com/Hsenabbass/ADTG/issues/31) · [Milestone report](../milestones/05-Model-Development.md) · [M3 study protocol](../milestones/03-Study-Design.md)

**Updated:** 26 November 2026. **Status:** The project owner approved this design on 25 November 2026 and closed #31. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Define a small model that can train locally and test whether explicit cross-relation training helps rank unusual events. Follow one observed event through the input and scorer, then read how training examples are made and which choices can be tuned. Implementation and evidence are linked from each section.

## Inputs and information boundary

Represent each observed event as $`e=(u,v,t,r,a)»$, with user $u$, computer $v$, source timestamp $t$, relation $r$, and allowed current attributes $a$. The task uses the session and device relations. Denote the configured relation set by $`\mathcal R»$. For a relation $`j\in\mathcal R»$, query three disjoint groups of observed events strictly before $t$:

| Group | Earlier events in relation $j$ |
|---|---|
| Exact pair | User $u$ on computer $v$ |
| User remainder | User $u$ on computers other than $v$ |
| Computer remainder | Users other than $u$ on computer $v$ |

For example, a 09:07 device connection may see a 09:00 sign-in on the pair. The elapsed time is 420 seconds. Every event at 09:07 reads the earlier prefix before the group is added to history. Keep up to the latest eight rows per group by default, using M3's canonical order to break equal-time ties. A separate 24-hour count uses all rows in the group from the inclusive window start up to the strict cutoff. Empty history has an explicit occupancy indicator. [Replay and sampling specification](05-2-Histories-and-Contrast-Sampling.md)

## Representation and anomaly score

Each retained edge supplies eight fields: three scope indicators, one scaled age, and a four-way action indicator. Let $`f(e,h)»$ denote these fields for past edge $h$. A shared network $`\phi_\theta»$ applies an affine map, ReLU, and another affine map. Both layers have width 16 by default. Let $`L_{j,b}(e)»$ be the retained rows for relation $j$ and group $b$, and $`n_{j,b}=\lvert L_{j,b}(e)\rvert»$ their count. Average the encoded rows to summarize the group:

```math
z_{j,b}(e)=
\begin{cases}
\mathbf 0 & n_{j,b}=0,\\
\dfrac{1}{n_{j,b}}\displaystyle\sum_{h\in L_{j,b}(e)}\phi_\theta(f(e,h)) & n_{j,b}\gt 0.
\end{cases}
```

For two encoded rows with first coordinates 2 and 4, the first coordinate of the average is 3. Each group also supplies occupancy, the trailing count, and the retained counterpart count. The counterpart count is the number of distinct computers in the user remainder, the number of distinct users in the computer remainder, or the occupancy of the exact pair. Each relation gives three further elapsed-time/availability pairs, for the inclusive pair, user and computer histories. Scale age or elapsed seconds $d$ by $`\log(1+d/3600)»$ and a count $n$ by $`\log(1+n)»$. A delay of 420 seconds gives about 0.110 and a true availability bit. A missing delay gives zero with a false bit.

The current-event vector contains daily and weekly source-clock sine/cosine values, action, initial role and department, and the relation tag. The week starts Monday. Category vocabularies come from training and include distinct missing and unknown values. Role and department stay in the current-event vector. IDs serve graph lookups and equality comparisons.

The default dimensions are 63 fields per relation block and 10 fixed current fields plus the two category vocabulary sizes. Concatenate the current vector with the two relation blocks in checkpoint order. A width-32 ReLU layer and an affine output produce one compatibility logit $g_e$. With frozen weights and genuine history, return

```math
s(e)=\sigma(-g_e)=1-\sigma(g_e),
\qquad \sigma(x)=\frac{1}{1+\exp(-x)} .
```

Compatibility of 0.85 gives a score of 0.15. Higher scores rank events as less compatible with the learned patterns. Estimating incident probabilities would require calibration evidence. Averaging retains the learned row summaries and can map different histories to the same representation. [Training, architecture and replay](05-3-Reference-Training-and-Checkpoints.md)

## Training examples and controls

Draw one enabled S/T/C family uniformly per genuine target and epoch. The event example and, where available, the separate R example share the same genuine target. A finite search gives each example at most one accepted alteration.

| Family | Intervention and eligible support |
|---|---|
| S — structure | Replace the computer with a different one observed in the warmup/training prefix. Rebuild histories and dependent fields. |
| T — time | Replace the timestamp with an earlier observed training timestamp. Both endpoints must have been observed strictly before it. Rebuild histories and time features at that cutoff. |
| C — context | Replace the action with the other valid action for the same relation. Reuse the histories. |
| R — cross-relation | Hold the event and its own relation block fixed. At the same cutoff, rebuild the other block from a different pair observed earlier in either relation. Match each group's occupancy and total-prefix volume bin. |

For S and T, try up to eight distinct candidates in sampled order. C has one candidate. Start R only when the event alteration succeeds and the original other block has history. Try up to 16 distinct donor pairs. For a group with $n$ earlier rows the volume bin is $`\lfloor\log_2(1+n)\rfloor»$, so 3–6 rows share bin 2. Matching uses complete prefix counts. The scorer's separate count feature uses the trailing window. Accept the first candidate that passes its support and visibility checks. A failed R search leaves the event example eligible. Every genuine event still enters the observed graph. [Example construction](05-2-Histories-and-Contrast-Sampling.md) · [Swap audit](05-4-Cross-Relation-Objective-and-Controls.md)

Switches zero direct S, T or C fields before encoding and remove the corresponding event alteration from the draw. Retrieval can still carry indirect information through scope, occupancy and recent-edge selection. The R comparison varies the training objective while providing both histories at scoring. S/T/C/R taxonomy flags describe an event relative to a reference. The 16 complete binary patterns and explicit unknowns are tracked in the model-independent [taxonomy probes](05-5-Correctness-and-Dependency-Probes.md#taxonomy-rules-and-witnesses).

The single-alteration budget follows the sampling design in [Poštuvan et al.](https://arxiv.org/html/2405.18050v2#S3) and their [implementation](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/train_tgb_linkanomdet.py#L366). The earlier-only supports follow M3. [GraphMixer](https://arxiv.org/abs/2302.11636) motivates the use of small networks and pooling in temporal graphs. Ranking performance on CERT remains an experimental question.

## Formal contract and verification

Let $E$ be the targets in an optimizer block with an accepted event alteration, and $`A\subseteq E»$ the targets that also have an accepted swap. Write $`g_e^{\mathrm{alt}}»$ and $`g_e^{\mathrm{swap}}»$ for the altered logits and $`\mathrm{sp}(x)=\log(1+\exp(x))»$ for softplus. The paired penalty pushes the genuine logit up and the altered logit down. The block loss is

```math
\begin{aligned}
L_{\mathrm{event}} &= \mathrm{mean}_{e\in E}
    [\mathrm{sp}(-g_e)+\mathrm{sp}(g_e^{\mathrm{alt}})],\\
L_{\mathrm{cross}} &= \mathrm{mean}_{e\in A}
    [\mathrm{sp}(-g_e)+\mathrm{sp}(g_e^{\mathrm{swap}})],\\
L &= L_{\mathrm{event}}+\lambda_R L_{\mathrm{cross}} .
\end{aligned}
```

Use $`\lambda_R=0.5»$ by default. Two event pairs and one swap pair give denominators two and one. An empty mean contributes zero. If $E$ is empty, skip the optimizer step. A genuine compatibility of 0.8 and an altered compatibility of 0.2 give a paired penalty of about 0.446. The trainer uses stable logit operations and requires finite losses, gradients and scores.

```text
TRAIN one epoch on a complete-group window
    Initialize replay from the allowed warmup and earlier training rows.
    For each complete timestamp group:
        Read genuine inputs from the strict prefix and stage eligible alterations.
        Commit only the genuine group.
        At an optimizer-block boundary or window end:
            Count eligible examples separately for each loss.
            Accumulate chunk gradients at fixed weights with the block counts.
            If event examples are eligible, clip and take one optimizer step.

SCORE a complete-group window from a checkpoint
    Load frozen weights and training vocabularies and rebuild the allowed prefix.
    For each timestamp group, compute all scores before committing genuine rows.
    If scoring fails, roll back the pending batch and record failed or unscored rows.
```

| Claim | Assumptions, argument and check |
|---|---|
| **5.1-C1 · Strict replay** | Given verified canonical timestamp groups and strict lookups, the prefix before the first group contains only allowed earlier events. Committing only the genuine group after its reads preserves the invariant by induction. The [scan oracle](../../tests/test_one_hop.py) checks ties, boundaries and resets. |
| **5.1-C2 · Exact remainder queries** | Given pair postings contained in both endpoint postings, subtracting pair counts gives exact remainder counts. The endpoint rank minus the removed pair rank increases exactly at retained rows, so binary search can select each latest rank. For a prefix of size $N$, a remainder group uses at most order $`K\log^2 N»$ for rank selection under indexed binary searches, with $K$ retained rows. The [scan oracle](../../tests/test_one_hop.py) checks dense pairs. |
| **5.1-C3 · One-family expectation** | For a target with a valid candidate distribution in every family, uniform family selection at fixed weights averages the three family-conditional expected penalties. Candidate failures and block normalization can change updates across runs. The [sampling record](05-2-Histories-and-Contrast-Sampling.md) tracks support and acceptance. |
| **5.1-C4 · Swap isolation** | With a valid donor and separate input blocks, replacing only the other block preserves every current and own-history coordinate. The replay receives only genuine groups. [Both swap directions are tested](../../tests/test_one_hop_cross_objective.py). |
| **5.1-C5 · Representability on the pairing fixture** | If the two blocks supply binary cues $x$ and $y$, two ReLU units compute the positive parts of $x-y$ and $y-x$. The logit $`1-2\lvert x-y\rvert»$ gives +1 for equal cues and −1 for unequal cues. This argument assumes the cues survive pooling. [The learning probe](05-5-Correctness-and-Dependency-Probes.md) tests that assumption separately from fitting the head. |

The design review checked feature dimensions, the elapsed-time and paired-loss examples, donor-bin boundaries, the four cue-pair logits, and the remainder rank rule for all excluded subsets of postings of lengths zero through eight. The linked tests cover the implemented paths. For the pairing example, exchange the opening and closing actions at ages 7 and 27 minutes. A ReLU unit can respond only to the recent opening by using an action indicator and an age threshold between those values. The average then preserves the cue for the test.

## Pilot defaults and tunable settings

| Role | Starting values or invariant |
|---|---|
| Model and optimizer | Retained edges **8** per group, count window **24 h**, edge widths **16 and 16**, scorer width **32**, R weight **0.5**, AdamW learning rate **0.001**, matrix decay **0.0001**, gradient clipping **1.0**, optimizer block target **256**. AdamW uses betas **0.9, 0.999**, epsilon **0.00000001**, and zero bias decay. |
| Sampling and execution | **8** S/T and **16** R attempts, chunk target **64**, pilot seed **42**, one epoch, float32, four intra-op and one inter-op thread. Changing a cap can change eligibility. Changing chunk size must preserve the block update within the declared numerical tolerance. |
| Architecture and study rules | Direct neighbors, group averaging, one S/T/C draw and a separate R exercise define this model. M3 governs chronology, genuine-only history, labels, splits and evaluation. Changes to an approved protocol rule require its amendment process. |

Widths and the edge, chunk and block sizes are positive integers. The time window, learning rate and clip are positive, and decay is nonnegative. The proposed fit uses a positive R weight. M6 will specify the matched R-off configuration, with a zero contribution from R. Record the resolved settings in each checkpoint. The history limit and R weight are initial candidates for a declared validation search.

The preflight uses 256 complete-group targets before a one-epoch 10,000-target fit. A zero-coverage relation or a large eligibility gap triggers review before scaling. Its guards are **45 minutes** total local time, **8 GiB** sampled process memory, **512 MiB** of new artifacts and **15 GiB** free disk before launch. Record any guard hit as a failure. CERT data and per-event artifacts stay on the local machine. The project reports about $100 available. The [5.6 pilot](05-6-Pilots-and-M6-Handoff.md) measures actual costs. [6.1](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) owns the validation budget and matched comparisons.

# 5.1 — Model design and development contract

[M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md) · [Issue #31](https://github.com/Hsenabbass/ADTG/issues/31)

**Updated:** 26 November 2026. **Status:** Version 2 design approved by the project owner on 25 November 2026. Issue #31 is closed. Implementation verification is tracked in 5.2–5.6. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal:** Build one local CPU model that scores a session or device event from the earlier graph and learns how the two kinds of activity fit together. Read the [worked event](#worked-event), then the [training exercises](#d--training-exercises), [formal checks](#e--formal-contract-and-verification) and [pilot limits](#f--local-preflight-and-handoff). Version 1's accepted design and evidence remain below and at [revision `02919ed`](https://github.com/Hsenabbass/ADTG/blob/02919ed36d96358cb07403c197e5d005f5732abc/docs/models/05-1-Design-and-Development-Contract.md).

## A — Requirements and starting design

Keep [M3](../milestones/03-Study-Design.md): score observed user-to-computer events causally, use self-supervised compatibility training through one scalar score, and retain the original populations, metrics and final comparisons. Reuse M4's prepared data, strict timestamp groups, prediction interface and evaluator. Version 2 starts with **one proposed model on CERT**, with all S/T/C inputs and the R exercise enabled. The reference and experimental variants belong to later comparison work. Until then the main model can demonstrate mechanics and a learned response to a controlled change. Detection improvement and gains specific to alignment remain open.

Choose **one hop, a shared small network for past edges, group averaging, and a single scoring network**. One hop means past edges touching the current user or computer. It preserves actual connections, actions and elapsed times. It drops indirect paths and can lose some ordering when different histories have the same summaries. The [old Mac profile](05-7-Runtime-Optimization.md#10k-mechanics-result) put about 67% of training time into history retrieval and preparing altered examples, including replacement searches. Reducing those inputs matters as much as reducing the network. Savings and score quality require measurement.

- [Poštuvan et al., §§3–5](https://arxiv.org/html/2405.18050v2#S3) guide the current-event attributes, a shared score, and the distinction between training changes and controlled anomaly tests. The [authors' code](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/train_tgb_linkanomdet.py#L366) chooses one of S, T and C per recorded edge. We use that budget with M3's earlier-only supports. Their five anomaly cases depend on their definitions. Our taxonomy keeps all 16 patterns, including S alone.
- [GraphMixer](https://arxiv.org/abs/2302.11636) gives precedent for using small networks and averaging in a temporal graph. Its link prediction results motivate simplicity. Which local graph evidence works on CERT is an empirical question. Attention, recurrent state and second-hop expansion are outside this starting design.
- Keep the verified replay and checkpoint interfaces. Inspect and reuse V1's posting-list lookup for earlier edges when it can run without child expansion, older sampling or feature-tree construction. Use compact input arrays and a small scorer specific to this design. Port a replay or sampler helper only if it meets the new semantics and cost needs. Preserve V1 code and evidence at the recorded revision.

## B — Evidence and controls

| Dimension | Direct evidence the model can use | Training change |
|---|---|---|
| S — structure | Which earlier edges belong to the exact pair or connect through one endpoint, and how many different counterparts appear among the retained edges. | Change the computer. |
| T — time | Calendar features, ages, elapsed times and trailing activity counts. | Move the event to an earlier eligible time. |
| C — context | The current action and initial role and department, plus historical actions. | Flip the action within the same relation. |
| R — cross-relation | Separate histories for each relation so the score can learn how they fit the current event and each other. | Replace only the other history with a comparable earlier one. |

Gate direct S/T/C fields before the shared network, including fields on the current event and fields inside each history block. The field tests in 5.5 must inspect the actual scorer input and the construction of training examples. A future training run with a field family disabled also disables its matching event alteration. Graph retrieval still uses endpoints, relation membership and recent order. Fixed scope positions, occupied slots and selection can retain indirect S/T evidence even when direct fields are gated. Report that effect when interpreting a switch. Treat a strict removal of such evidence as a separate retrieval design. Switching off R training leaves both genuine histories available. Removing the other history at scoring asks a different question.

The 16 taxonomy rows are patterns of four yes/no flags on an event. They describe what deviates from a reference, while a feature switch changes what the model receives. S concerns a connection relative to earlier pair/endpoint use. T concerns when or how often it occurs relative to the relevant earlier activity. C concerns the action or allowed attributes relative to an appropriate prior group such as users with the same role. R concerns the fit of a fixed event and own history with the other relation. For controlled fixtures, specify the reference pattern and the allowed deviations before constructing examples. An unavailable reference yields an unknown flag. A changed training field does not assign the other flags. CERT incident labels do not assign S/T/C/R flags. The model always produces one score.

## C — Read and score one event

### Worked event

At 09:07 Maya plugs a device into PC-12. The model can see an earlier device edge on the pair, a 09:00 sign-in on the pair, Maya's activity on other computers and other users' activity on PC-12. It groups each of those by relation and connection. A separate event at 09:07 supplies no history for this score. If the pair's last earlier sign-in was at 09:00, its pair-session elapsed time is 420 seconds. A new computer still gets a score with explicit empty-history indicators.

Every edge belongs to one group per relation for this query: the exact user/computer pair, the same user with a different computer, or the same computer with a different user. Keep the latest **eight** strictly earlier edges per group, breaking equal-time retention ties by the canonical order in M3. Keep the **24-hour count** of all earlier events in each group, even when more than eight edges qualify. An edge exactly 24 hours earlier is included in that count. Also retain M3's inclusive user/computer/pair elapsed times and availability flags per relation. The group lists are disjoint. The inclusive elapsed features answer separate questions and may refer to the same latest event.

For each retained edge, concatenate its scope indicators (S), log-scaled age relative to the target (T) and action one-hot vector (C). Pair/user/computer scope indicators have three positions; the action vocabulary has four positions in the CERT run. Use zeroed fields for a disabled group. Feed the row into a shared affine map to width 16, apply ReLU, then an affine map to width 16. Average these learned edge vectors within the group. An empty group gives a 16-vector of zeros and a false occupancy bit. Keep the occupancy bit even if an observed group's mean is zero. Process action and age together before averaging so a recent sign-in and an equally recent sign-out can have different effects.

A relation's score input is its three groups in a fixed order, each with the averaged vector, occupancy, transformed trailing count (T) and transformed retained counterpart count (S). The counterpart count is the number of distinct computers in the user remainder, the number of distinct users in the computer remainder, and the occupancy of the exact pair. IDs are used only for equality. Three inclusive elapsed/availability pairs follow these groups. The current-event vector has source-time sine/cosine pairs for day and week (T), the action and initial role and department via training-only one-hot vocabularies (C), and a one-hot relation tag. Use explicit unknown and missing category values. Roles and departments are current-event inputs only, which avoids a recipient/donor role mismatch inside the history block. All relation-specific history fields stay inside the replaceable block.

For a nonnegative age or elapsed time in seconds, use $`\log(1+\Delta t/3600)`$; a missing elapsed entry is zero plus a false bit. A 420-second delay gives about 0.110 plus a true bit. Transform a count of n by $`\log(1+n)`$. Use source-calendar day/week cycles, with the week starting Monday. The input to the scorer is the current vector followed by the separately available relation blocks, in the order persisted in the checkpoint. A width-32 ReLU hidden layer and an affine scalar output produce the logit g, a real-valued compatibility score before conversion to a number between zero and one. The score returned to the evaluator is $`s=\mathrm{sigmoid}(-g)`$, equivalent to one minus compatibility. Compatibility 0.85 gives anomaly score 0.15. It expresses fit to the training exercise. Incident probabilities would require separate evidence.

The history interface takes an ordered list of active relation names. The first configuration is session/device. Each past edge has eight inputs and each relation block has 63 coordinates. The current vector adds ten coordinates plus the role and department vocabulary sizes. The scorer sees 126 history coordinates for two relations, even when one has no earlier events. Additional named blocks can reuse the interface with input widths and checkpoints defined for the configured relation set. A future third relation first adds history while keeping the original scoring population fixed. Scoring that relation is a separate experiment. Both are outside the current scope.

## D — Training exercises

For each observed training target and epoch, draw one active family uniformly from S/T/C. Use a fixed event key and a recorded seed. Generate at most one visible event alteration. With all three families usable, 300 observed targets yield up to 300 altered event rows instead of 900. This lowers one source of cost, while keeping fewer exercises per pass. Count the chosen and valid families by relation across epochs. Use a different keyed draw stream each epoch; even coverage is an expectation, not a guarantee.

| Family | Starting support and validity rule |
|---|---|
| S — computer | Draw a different computer from those observed before the target in warmup/training. Keep the user, time, relation and action. Rebuild both histories and all dependent fields. |
| T — time | Draw a distinct earlier timestamp containing an observed training event. Require both endpoints to have been seen strictly before the candidate time. Keep the pair, relation and action. Rebuild both histories, clock features and elapsed times at the changed cutoff. |
| C — action | Use the other valid action of the same relation. The query pair and cutoff are unchanged, so reuse the two history blocks. |
| R — alignment | Keep the current event and own history. Draw an earlier alternative pair from the observed warmup/training prefix in either relation. Use its other-relation history at the recipient's cutoff. Compare availability and approximate volume per group. Replace the entire other block, with only local scope identities exposed to the scorer. |

For S and T, sample up to **eight** distinct candidates without replacement from an indexed support. Test in sampled order and take the first valid visible input. C has one candidate. Exhaustion gives no event loss for that target in that epoch. Keep the chosen family in the audit. Keep every genuine target in history and every evaluation event scoreable. For R, use up to **16** distinct alternate pairs sampled without replacement. Try R when the event exercise has a valid example and the other history is nonempty. At a fixed cutoff require the three other-history groups to match occupancy and volume bins. The bin for a group with n strictly earlier records is $`\lfloor\log_2(1+n)\rfloor`$ (e.g., counts 3–6 share bin 2 and zero is alone). Compute the bin with integer bit length minus one. Matching uses total prefix counts. The scorer uses trailing 24-hour counts. Check cheap support and signature first, then construct the visible block for a candidate that passes. Treat the donor roots as the recipient roots inside the replacement. The local scope encoding already represents this mapping because the scorer sees no global history identities. Give the event its ordinary loss when the R search fails. Later matched controls must use a common eligibility mask under M3. This first proposed fit uses the eligible population defined here.

Check visibility using the scorer's post-mask fields before learned maps. Compare the current vector, group summaries and the distribution of retained edge rows within each group. Averaging is insensitive to order and to uniformly repeating a group's rows. Use exact tuple equality for fixed fields and normalized multiplicities for the pooled rows. Reject alternatives identical under this representation. For R, require an exact match on the event and all untouched blocks. Distinct visible inputs can still have the same learned score. Record misses by cause, selected family, relation, donor occupancy and volume, and changes in recency or other cues. Profile coverage before spending on large runs. Candidate choices never change the underlying graph.

Derive separate deterministic random streams for initialization, family choice, event attempts and donor attempts from the saved seed, epoch, canonical original event index, stream name and relation slot as applicable. Candidate supports and ordering are derived from genuine observations. Use uniform discrete index sampling and record the seed derivation and algorithm in 5.2 before any fit. Positive and altered inputs are task examples. Recorded training events can include incidents, and altered inputs can describe plausible behavior.

## E — Formal contract and verification

Let R be a finite configured set of relation names and e an observed edge (user, computer, timestamp, relation, allowed attributes). For relation j in R, H_j(e) contains only strictly earlier observed edges of type j that touch e's user or computer. Let L_{j,b}(e) be the latest up to K edges of its disjoint scope b. In the first fit, K is 8 and there are three scopes for each of the two relations. Let f(e,h) be the fixed numeric row described in C for a retained edge h and let phi be the shared width-16 network described there.

```math
z_{j,b}(e)=
\begin{cases}
\mathbf{0} & n_{j,b}=0,\\
\dfrac{1}{n_{j,b}}\displaystyle\sum_{h\in L_{j,b}(e)}\phi(f(e,h)) & n_{j,b}\gt 0,
\end{cases}
\qquad n_{j,b}=\lvert L_{j,b}(e)\rvert.
```

The vector z represents a group's retained history. The summary also includes an occupancy bit and the two counts from C. For example, if two retained edges give first coordinates 2 and 4, the first coordinate of z is 3. An empty group has first coordinate zero together with its separate empty indicator. The scorer concatenates the fixed fields and these group summaries to obtain g.

For a block of genuine training targets, let E be those with a valid event alteration, and let A be those with a valid other-history replacement under D. For each e, g is its genuine logit, the event alteration has logit g_alt, and the R swap has logit g_swap. Let $`\mathrm{sp}(x)=\log(1+\exp(x))`$ be softplus. The two losses are separate averages:

```math
\begin{aligned}
L_{\mathrm{event}} &=
\mathrm{mean}_{e\in E}\left[\mathrm{sp}(-g)+\mathrm{sp}(g_{\mathrm{alt}})\right],\\
L_{\mathrm{cross}} &=
\mathrm{mean}_{e\in A}\left[\mathrm{sp}(-g)+\mathrm{sp}(g_{\mathrm{swap}})\right],\\
L &= L_{\mathrm{event}}+0.5L_{\mathrm{cross}} .
\end{aligned}
```

An empty mean is zero and a block with no event terms takes no optimizer step. Positive logits are rewarded for recorded inputs and negative logits for altered inputs. For a genuine compatibility of 0.8 and altered compatibility of 0.2 the exercise loss is about 0.446. The repeated genuine term in R follows M3. The 0.5 weight carries forward V1's starting value and remains a provisional default. Use stable binary cross entropy on logits and stable sigmoid scoring in float32. Check finite loss, gradients and scores. Record a failure rather than dropping a prediction.

```text
TRAIN ONE EPOCH on complete groups, using a label-free prepared prefix
    reset replay and read warmup; replay earlier training rows as history
    for each optimizer block ending at the first whole group at or above 256 targets:
        keep weights fixed across its complete timestamp groups
        for each group:
            for each event in the group:
                build genuine input from the strictly earlier prefix
                draw one event family and find its valid alteration if possible
                when eligible, find an R replacement using the same cutoff
                stage genuine and valid altered inputs for the losses
            commit only the genuine group in canonical order
        if E is nonempty:
            for each chunk of at most 64 targets:
                add gradients using the full block's separate task denominators
            clip the accumulated gradient and take one optimizer step

SCORE using a saved checkpoint
    load frozen parameters and training-only preprocessing
    reset and replay the complete allowed earlier split(s)
    for each target timestamp group:
        stage all scores from the strictly earlier prefix
        if group scoring fails, record failures and stop without a commit
        commit the genuine group and retain its staged scores
```

Run the last nonempty training block even when it has fewer than 256 targets. Accumulating chunk gradients at fixed weights yields the block gradient in exact arithmetic because differentiation distributes over the weighted sum. 5.3 checks numerical agreement. For a scoring failure, invalidate the run through the shared interface and preserve explicit failed and unscored rows. A retry starts from the same genuine prefix without a partly committed group. Store ordered relation names, transform and vocabulary identities, model configuration, seeds, checkpoint hashes, timing and eligibility. Validation and held-out scoring follow M3 and use separate manifests and labels outside the detector.

| Claim and evidence kind | Assumptions, reasoning and verification due |
|---|---|
| **5.1-V2-C1 — Strict earlier history, conditional argument** | Assume complete canonical groups and correct strict prefix lookups. Before the first scored group the state is its allowed prefix. Reading only earlier timestamps and committing the genuine group after its reads establishes the invariant at the next group by induction. A changed timestamp uses its own strict cutoff. 5.2 checks queries against direct filtering, including tied timestamps and replay resets; 5.5 checks no labels or altered edges enter state. |
| **5.1-V2-C2 — Scope counts and bounded queries, conditional argument** | With canonical pair postings contained in both endpoint postings, counts for a remainder equal endpoint counts minus pair counts on the same interval. For a prefix ending at an endpoint posting position, the kept rank is the number of endpoint keys through that position minus the number of removed pair keys through it. It never decreases and increases by one precisely at a kept row. Binary search therefore selects the desired latest ranks without scanning repeated pair events. 5.2 checks the indexed result against a direct oracle, including dense pairs. |
| **5.1-V2-C3 — One alteration, conditional argument** | Fix the current weights and an event for which each family yields a valid alteration. Uniformly selecting one of the three means its expected negative penalty is one third of their sum, by the definition of expectation. This per-event statement does not imply the same optimizer trajectory, especially when family acceptance and the block denominators vary. 5.2 records family attempts and successes. 5.6 measures coverage and cost. |
| **5.1-V2-C4 — A swap changes only its slot, conditional argument** | A scorer input consists of a current vector and separately stored relation blocks. Replacing exactly one block leaves all other coordinates equal and scope counts inside that block move with the replacement. The branch from genuine graph to scorer state remains read-only during substitution. 5.5 checks equality of untouched fields, replacement availability/volume and state identity. A higher score for actual incidents remains an empirical hypothesis. |
| **5.1-V2-C5 — The small head can distinguish a pairing, conditional argument** | Assume each relation block exposes one binary cue, x for the session pattern and y for the device pattern. Both cue values appear equally in each relation alone. In this fixture, define a match by x=y. Two hidden units can compute the positive parts of x−y and y−x. Their sum is the absolute difference. With bias 1 and weight −2 on both units the logit is 1 for a match and −1 for a mismatch. This proves representability when the cues survive pooling. 5.5 checks the cues and tests learning on controlled inputs. A CERT detection gain is an empirical question. |

The cost bound is conditional on indexed postings: with N observed prefix events and constant scopes per relation, count/elapsed queries take logarithmic searches. Selecting up to K retained edges from a remainder takes at most K rank searches, each using an endpoint search and pair ranks (at most order K times log squared N per group). Check signatures before fetching full donor edge rows. Per target, the retry caps prevent unbounded materialization. Scoring then processes at most K records per group with fixed width. Index size still grows with the permitted observations. Actual preparation, materialization, fitting and scoring times need measurement. Any reusable input is keyed by cutoff, scopes, relation and configuration. Training examples and learned features are regenerated when their keys or weights change.

**Small worked checks.** As illustrated in C, a 09:00 edge is visible at 09:07 and a 09:07 edge is excluded. If the exact pair has two earlier interactions and the user's posting has five, three are in the user remainder. For R, construct two earlier session events at ages 7 and 27 minutes with one sign-in and one sign-out. Exchange the actions at the two ages, keep the same device history, and check that the counts and masks agree while the visible action/age rows differ. On those fixed ages a ReLU unit can produce a positive value only for the recent sign-in, using the action indicator and an age threshold between the two values. Averaging then yields two distinct values that an affine map in the scorer can scale to 0 and 1 on this fixture. Build an analogous device cue and test all four cue pairs from C5. CERT has no labels for that fixture's taxonomy.

## F — Local preflight and handoff

Starting settings for the first implementation review are K=8, width 16 for past edges and 32 for the scoring hidden layer, one 24-hour count, S/T attempt cap 8, R cap 16, and R weight 0.5. Use AdamW with learning rate 0.001, betas (0.9, 0.999), epsilon 0.00000001, matrix decay 0.0001 and no bias decay. Clip gradient norm at 1.0. Start on CPU in float32 with seed 42 for a single mechanics pass. These values define a starting point, not tuned settings.

5.2 will check retrieval and examples with tiny streams. 5.3 will implement the proposed model's training, saved checkpoint and scoring path. 5.4 will verify the R objective and replacement isolation. 5.5 begins with 5.1's assumptions and follows the checks through implementation. Only after these checks, 5.6 measures a complete-group 256-target mechanics check and, if it passes, a one-epoch 10K check on the same training window used by V1's local timing. Use preceding genuine history and frozen scoring on that window for a throughput check. This preflight supports mechanics and resources. Record index preparation, contrast attempts, eligible terms, training and scoring separately, with local artifacts and provenance. A zero-coverage relation or a large eligibility imbalance triggers review of the search before increasing the workload.

Plan for four CPU intra-op threads and one inter-op thread, at most **45 minutes total local wall time** for these initial checks, an **8 GiB sampled process-memory ceiling**, **512 MiB** of new run artifacts and **15 GiB** free disk before launch. A guard hit is a recorded failure. The practical starting target is roughly half the V1 training time on the matched 10K window. A changed architecture and sampler mean it is a resource benchmark, with no quality equivalence claim. On 26 November the owner deferred further runtime optimization after reviewing the pilot timings. [6.1B](../evaluation/06-1-Comparison-Readiness.md#61b--integrated-readiness-after-m5) measures the planned validation workload and sets the comparison budget. The project reports about $100 available. The initial scope uses local compute, and CERT use remains local under M2.

### Pilot defaults, tunable settings and fixed rules

The first pilot uses one configuration. Make the following settings explicit in the implementation so later runs can change and record them. The values in this contract describe the default run.

| Kind | Starting values and when to change them |
|---|---|
| **Model and training hyperparameters** | Latest edges per group **8**, trailing count window **24 hours**, edge widths **16 and 16**, scorer hidden width **32**, R loss weight **0.5**, learning rate **0.001**, matrix decay **0.0001**, gradient clip **1.0**, and optimizer block target **256**. All are adjustable. Widths, edge limit and block target are positive integers. The window, learning rate and clip are positive. Decay is nonnegative. A proposed fit uses a positive R weight. In the later reference, weight zero removes the extra loss. Record AdamW's betas, epsilon and bias-decay policy with the run. |
| **Sampling and run settings** | The **8 S/T attempts** and **16 R attempts** are configurable positive integer limits. Use cost and usable-example coverage to set them, since changing a cap can change which events contribute to training. Keep the caps and sampling rules matched where the comparison calls for it. The **64-target chunk** and thread counts control memory and execution. A changed chunk must preserve the block update within the declared numerical tolerance. Seed **42** identifies the pilot. Record seeds, precision, epochs and resource limits for each run. |
| **Design choices for the first version of the new model** | One hop, averaging, one S/T/C alteration and a separate R swap define the starting model. Compare changes to those choices separately. A change to the R volume-matching rule also needs its own coverage and shortcut check. |
| **Study rules** | Strictly earlier history, whole timestamp groups, genuine-only history updates, separate incident labels, the approved split and evaluation rules, and the final comparisons follow M3. Change an approved rule through the protocol's amendment process. |

Save the resolved values with every checkpoint. Measure the defaults in the local mechanics pilot. Use the results to choose a small, declared validation search in M6. The history limit and R weight are the first candidates because they directly affect graph cost and how strongly the model learns the relation fit. Any change to the count window, widths or optimizer settings needs a fresh fit. Held-out data stays reserved for the frozen evaluation.

**Design checks, 25 November:** Local calculations confirmed the feature dimensions, the elapsed-time and loss examples, the donor-bin boundaries, the two action/age examples and all four logits in the pairing example. An exhaustive small check of endpoint postings of lengths 0–8 and all excluded subsets confirmed the remainder rank rule. These are checks of the design examples. The production implementations and numerical tests belong to 5.2–5.5.

**5.1 exit:** Goals, input fields, training support, equations, failure cases, checks and bounded preflight have been specified. The feasibility of meaningful R matches, measured speed and ranking quality remain unresolved. The project owner accepted the design on 25 November 2026 and authorized work on 5.2. If a scope, objective or final comparison rule fixed in M3 needs to change, record and approve that amendment separately before relying on the change.

<details>
<summary>Version 1 — accepted historical design, settings and evidence</summary>

**Historical scope:** The following record applies to the first implementation and its bounded readiness. Its settings, gate decisions and acceptance describe that version.

**Updated:** 9 November 2026. **Contributor:** Codex (documentation and source review). Human design owner and independent reviewer remain unassigned.

**Status:** The project owner agreed Gates A–C on 8 November 2026 and approved Gates D–F on 9 November 2026 in this conversation. The Gate F approval covers preflight only. The remaining run budget awaits measurements. Independent technical review remains pending.

## Goal and reading route

Test what structure (S), time (T), context (C) and cross-relation interaction (R) contribute, separately and together. Gate A defines the research questions and approved scope.

**Our route:** agree requirements → define controllable information and learning → justify retrieval and representations → compare architecture options → specify mathematics and experiments → agree preflight and measure costs → implement and verify later.

Sections 1–4 record the approved design decisions in order. [Gate E](#gate-e-approved) follows one event through the approved equations and training procedure, then defines the comparisons and probe checks. Section 5 tracks gates and section 6 keeps the tuning register. [Gate F](#gate-f-approved) budgets preflight and explains how we’ll set later run limits.

### What happened to the previous design?

The earlier model, 24h/32-record retrieval, dimensions, formulas, donor rules, optimizer, runtime, two epochs and 64-hour budget are historical candidates. No experiments depended on them.

Recover the exact earlier version from Git revision `69d62aa3cfac5331a0df6cf1b45b812aabef4695` at this path or the temporary copy at `/private/tmp/adtg-m5-reset-2026-11-08/05-1-previous-design.md`. Its arguments and rendering checks apply to the historical design.

## 1. Agree requirements before implementation choices

A requirement describes behavior we need. An implementation choice describes one way to obtain it. For example, “no future information” is a requirement; “retrieve the latest 32 records” is a choice.

| Requirement | What we must specify and check |
|---|---|
| Earlier information only | Every feature, neighbor, donor and learned state uses its permitted prefix. Simultaneous events cannot observe one another. |
| Honest training and evaluation | Incident labels remain outside detector inputs, losses and sampling; preprocessing fits training only. Selection exposure is logged; real test stays reserved. |
| Explicit graph use | Define nodes, event edges, direction, relation types and how connections affect retrieval or propagation. Tabular storage alone neither establishes nor prevents graph learning. |
| Controllable S/T/C/R learning | Identify information paths, training signals and interactions for each dimension; support deliberate component and combination comparisons. |
| Reliable state and outputs | Generated examples never alter genuine history. Missing/new entities remain scoreable; failures are recorded. Frozen checkpoints reconstruct the right prefix. |
| Fair comparisons | Match or disclose information, capacity, training effort, eligibility and development opportunity. Added branches must not confound the proposed-versus-reference comparison. |
| Mathematical accountability | Define assumptions and procedures before relying on them; distinguish conditional arguments, code checks, empirical findings and unproved hypotheses. |
| Practical and reproducible work | Reuse verified infrastructure; declare resource ceilings, seeds, configurations, provenance and stopping rules before execution. |

The existing M3 rules are our current starting contract, not an obstacle to reasoned improvement. The owner authorized revisiting earlier decisions on 8 November. For a disputed rule, record **old decision → problem/evidence → alternatives → proposed change → affected code/data/comparisons → adoption and rechecks**. A proposal does not silently change the operative protocol. Update M3 and dependent records together when a change is adopted; retain the old version and findings. M4's historical completion remains true, even if a new requirement needs new work or invalidates reuse of an artifact.

<a id="gate-a-approved"></a>

### Gate A decision — approved, 8 November 2026

**Approval:** the project owner explicitly approved the five-part Gate A recommendation in this conversation. Codex records that decision; no separate independent reviewer approval or proof review is implied.

1. **Goal:** develop a detector that supports explicit investigation of S/T/C/R individually and in relevant combinations. Ask whether separation helps compared with joint learning, which dimensions/interactions help, and whether explicit cross-relation learning adds value beyond access to both histories. Separation is a hypothesis, not an assumed benefit.
2. **Task/scope:** rank observed CERT session/device events on the existing user–computer graph, covering Logon/Logoff/Connect/Disconnect. Use permitted current attributes and strictly earlier graph activity; return one overall anomaly score. The design exposes relation types through an extensible interface; implementing or guaranteeing new relation types is outside the initial scope. Attack classification, incident reconstruction and future-event prediction are outside the initial task.
3. **Capabilities:** learn from connections, timing, attributes and cross-relation relationships; support controlled dimension/interaction comparisons and separated-versus-joint processing; respect information boundaries; handle absent history/new entities; reproduce saved-model scoring; state mathematics and testable claims. Four branches/losses/scores are not required or selected.
4. **Foundation:** retain graph mapping, prepared data, chronological partitions, annotation separation, reserved test and M4 infrastructure. M3 scoring/training rules remain operative starting choices; argue and record concrete conflicts before adopting replacements. The previous 5.1 settings remain unselected candidates. No specific M3 amendment is adopted here.
5. **M5 success/limits:** deliver a justified, implemented, verified and full-development-feasible model family, agreed comparisons, reproducible artifacts, costs and limitations for M6. Favorable performance, global optimality, perfectly independent dimensions, calibrated attack probabilities and exhaustive combination/model searches are not acceptance requirements.

**Handoff:** Gate B defines controllability and diagnostic meanings; C handles retention/representation; D selects architecture/objectives; E specifies equations/procedures/experiments; F sets run priorities and resource limits. Gate A does not choose those solutions. Independent review and named implementation assignments remain outstanding before dependent implementation.

<a id="gate-b-approved"></a>

## 2. Gate B — Controllability and comparisons (approved)

**Approval:** the project owner approved Gate B, including the 16-option table, priorities and reasons, on 8 November 2026 in this conversation. Codex records the decision. No independent technical review, implementation or empirical validation is implied.

**Goal:** turn Gate A's requirement for controllable S/T/C/R learning into a clear organization and comparison policy. **Outcome:** separately identifiable S/T/C processing within each relation, learned cross-relation interaction, targeted learning signals, and the prioritized configurations below. C records retrieval and retention, and D records the approved architecture and objectives. E specifies numerical anomaly criteria and exact loss equations. F sets execution budgets.

### B1. Organize information and learning

Keep session and device activity distinct. Within each relation, use separately identifiable learned processing of structure, time and context. R learns alignment across those relation-specific representations. This selects an organization, not six particular neural modules. A matched joint-S/T/C version tests whether separation helps. All variants return one overall anomaly score.

| Aspect | Learning target | Agreed training signal |
|---|---|---|
| S — Structure | Connection patterns: pair recurrence, neighborhoods and graph relationships | Valid alternative destination computers; reconstruct affected histories/features. |
| T — Time | Calendar patterns, gaps, order and activity rates | Permitted earlier timestamps; reconstruct history at the altered time. |
| C — Context | Compatibility of actions and permitted attributes, including relation/role/department | Alternative valid actions within the same relation; do not arbitrarily corrupt immutable attributes. |
| R — Cross-relation interaction | How the event and its same-relation behavior fit the other relation's earlier activity | Matched replacement of the other-relation history, preserving the target and non-replaced information. |

Use S/T/C contrasts in the common event-training task. The proposed variant adds R training; its reference has the same information, architecture and S/T/C training without the R objective. Four separate losses are not selected. Exact sampling distributions, eligibility, fallback, weights and update rules belong in E under the current M3 contract or an explicitly adopted amendment.

Generated examples are artificial contrasts, not guaranteed attacks or pure anomaly types. An endpoint or timestamp change can also change context or relation alignment. Check those effects rather than assuming isolation. Receiving an input or gradient does not establish learning the intended behavior.

### B2. Give each switch one meaning

Distinguish three controls:

- **Information control:** retrain without specified S/T/C input paths, or without the other relation's history. This asks what can be learned without that information.
- **Training control:** retain information but remove its targeted contrast family or the R objective. This asks what the explicit training signal contributes.
- **Interaction control:** retain specified representations but restrict their combination. Such a claim requires a verifiable architectural restriction later; zeroing a loss weight is insufficient.

For the configuration table, **R means cross-relation training on**, not access to the other history and not a claim that only R abnormalities are present. Without R, both histories remain available and the model may still learn their dependencies implicitly. Apply each S/T/C input switch consistently across both relations for the main comparison family; asymmetric exclusions are separate, optional questions.

Audit every path through features, retrieval, messages, memory, caches, fusion and score. Removing hour-of-day while keeping elapsed times is a calendar-feature ablation, not removal of all time information. Recency sampling can expose timing, windowed counts mix structure/time, and mixed-relation paths can expose cross-history information. Keep timestamps for enforcing chronology even when explicit temporal learning inputs are disabled. Declare residual overlap instead of promising perfectly independent representations.

If a contrast changes only inputs a variant cannot see, it is not an effective contrast for that variant. Such contrasts are excluded or adapted prospectively, with effort accounting and the same policy within each R-off/on pair; E supplies the exact sampler specification. If both inputs and the sampling policy change, do not attribute the result solely to input removal.

### B3. The 16 model options and their priority

Eight S/T/C input subsets × R training off/on give these **16 model-switch options**. Excluding the two no-behavioral-input cases leaves **14 meaningful candidates** under this switch definition. Other architecture, training or access controls can create further configurations; 16 is not a universal model count.

| # | Configuration | Priority | Reason |
|---|---|---|---|
| 1 | **STC** | **Highest** | Full-information reference; establishes what ordinary training learns. |
| 2 | **STC + R** | **Highest** | Full proposed model; comparison with #1 tests the added value of explicit cross-relation training. |
| 3 | **TC** | **High** | Removes structural inputs; comparison with #1 tests their contribution when time/context remain. |
| 4 | **TC + R** | **High** | Tests whether cross-relation training helps without explicit structural inputs. |
| 5 | **SC** | **High** | Removes temporal inputs; tests their contribution when structure/context remain. |
| 6 | **SC + R** | **High** | Tests whether cross-relation training helps without explicit temporal inputs. |
| 7 | **ST** | **High** | Removes contextual inputs; tests their contribution when structure/time remain. |
| 8 | **ST + R** | **High** | Tests whether cross-relation training helps without contextual inputs. |
| 9 | **S** | **Secondary, worthwhile** | Tests connectivity alone; helps identify reliance on recurrence/topology. |
| 10 | **S + R** | **Secondary, worthwhile** | Tests whether relationships between the streams' connection patterns add value. |
| 11 | **T** | **Secondary, worthwhile** | Tests whether timing, gaps and rates alone carry useful detection information. |
| 12 | **T + R** | **Secondary, worthwhile** | Tests cross-relation timing dependencies without structural/contextual representations. |
| 13 | **C** | **Secondary, worthwhile** | Tests whether action/attribute compatibility alone carries useful detection information. |
| 14 | **C + R** | **Secondary, worthwhile** | Tests dependencies between relation-specific action/context patterns. |
| 15 | **None** | **Exclude as a substantive model** | No behavioral inputs remain. A constant/prior score is a cheap sanity baseline, not a meaningful learned competitor. |
| 16 | **R alone** | **Exclude as specified** | R needs behavioral representations to relate. With S/T/C genuinely absent, it cannot test the intended dependency learning. |

**Execution priority:** #1–#8 are the core comparisons. They remove one aspect at a time from the full model under both objective conditions. #9–#14 test stand-alone sufficiency, a different question; defer them from the initial matrix without claiming they are weak, invalid or redundant. Leave-one-out comparisons do not fully identify every higher-order interaction.

Add two full-input joint-S/T/C comparators, R training off/on, and retain M3's full-input same-relation auxiliary and shuffled-training controls. This gives **12 initial learned configuration identities before seeds, tuning or retries**: eight core + two joint + two auxiliary controls. It is not 12 fits or the whole execution plan. Classical baselines are separate; prediction-only interventions reuse checkpoints. E specifies comparisons and F costs execution before runs.

**Reject or merge cases for an actual reason:**

- Reject an ablation if supposedly removed information remains accessible through another path.
- Exclude R training with no access to replaced-history information as an alignment test. It can still change training, so it is not equivalent to removing the objective.
- Merge configurations only when information paths, computation, losses and update rules are equivalent. Correlated inputs or overlapping dimension names do not establish equivalence.
- Do not require every feature × contrast × access × fusion × architecture combination. Additional configurations need a named question and prospective trial accounting.

These exclusions apply to model configurations, not to anomaly patterns. In particular, the R-only anomaly pattern remains meaningful: an event can look ordinary in S/T/C while violating their cross-relation alignment; detecting that violation still requires behavioral inputs.

### B4. Keep the anomaly taxonomy separate

The **16 anomaly patterns** are none; S/T/C/R; ST/SC/SR/TC/TR/CR; STC/STR/SCR/TCR; STCR. They describe abnormality criteria for an event, not which model inputs or losses are enabled. Keep every pattern visible, including none. Unknown flags stay outside complete binary assignments; an untriggered flag does not certify benign activity.

For each flag, specify its reference population, conditioning information, abnormality rule and unknown case in E. C uses a declared action/role/department reference rather than requiring observations of that exact pair: a new pair can have familiar context, so S does not automatically imply C under this operational choice. R means unexpected cross-relation alignment and can coexist with any S/T/C flags.

Use controlled synthetic histories with explicitly specified regularities. Begin with no abnormality and single-dimension violations, then construct combined violations and check all four flags. Moving an event to midnight can change both T and R; report a coupled case unless the other criteria are preserved. Each taxonomy row records definitions, candidate construction/realizability, preservation checks, status and real-data support. Synthetic realizability and occurrence in CERT are different questions. No pattern is removed merely because CERT does not exhibit it, and incident labels alone do not assign taxonomy flags.

### B5. Basis, evidence and handoff

[Learning-Based Link Anomaly Detection](https://arxiv.org/html/2405.18050v2), §§3–4, motivates targeted temporal/contextual training beyond destination corruption. We do not adopt its structural-implies-contextual rule or unrestricted timestamp sampling. [TGN](https://arxiv.org/html/2006.10637v3), §5.2, demonstrates module ablations; [dynamic-link evaluation research](https://arxiv.org/abs/2207.10128) motivates inspecting contrast difficulty. These sources support the approach, not this exact matrix or a promised anomaly benefit.

[Locatello et al.](https://arxiv.org/abs/1811.12359) identify non-identifiability of unsupervised disentanglement without suitable biases in their setting. That result is not a theorem about our model; it motivates explicit assumptions instead of claiming named branches discover uniquely independent factors.

**Checks already performed:** temporary enumeration checked eight input masks, 14 nonempty-mask/R-objective candidates and eight core configurations. Illustrative pairings (0,0)/(1,1) versus (0,1)/(1,0) preserve each marginal but change joint alignment, establishing that an S-only, T-only or C-only cross-relation dependency is logically possible in a toy setting. When replaced history has no path to the score, identical positive/negative inputs still create an auxiliary penalty favoring compatibility 0.5; the objective does not vanish. These are logical/arithmetic checks, not CERT realizability, trained-model results, independent proof review or implementation evidence. The temporary script is `/private/tmp/check_gate_b_cases.py`.

**Handoff.** C–F specify retrieval, architecture, thresholds, contrasts, checks and run limits.

<a id="gate-c-agreed"></a>

## 3. Gate C — Retrieval and representation (agreed)

**Decision record, 8 November 2026.** The owner agreed to retrieval, representation, cumulative summaries and portability. Implementation, independent review and empirical checks remain open.

### C1. Retrieve recent and older activity separately

For target Alice → PC-7 at time t, keep session/device histories separate. Each relation has three disjoint scopes: the Alice–PC-7 pair, Alice with other computers, and other users with PC-7. Pair events are excluded from the two remainder scopes. All genuine incident-associated history stays eligible; labels do not select records.

In each scope, retrieve the **latest 32 eligible records plus up to 32 uniformly sampled older records**, without replacement. Older means the eligible prefix excluding those latest records. There is **no 24-hour age cutoff**. Sparse scopes return fewer records; padding is masked and never duplicates real observations to fill a quota. A fixed recorded sampling seed and stable event-based priorities make sampling reproducible across matched variants/checkpoint replay. Canonical event ordering resolves equal-time cutoffs and sample-priority ties.

The policy combines fresh detail with access to longer history. Fixed windows discard all older detail; recent-only sampling can be dominated by bursts; uniform-only sampling can miss fresh activity; complete-prefix encoding grows with the stream. **32 has no special statistical significance:** it is the initial quota, not a proved sufficient sample size or optimum. The same distinction applies to second-hop fan-out four. Any later quota comparison is small, prospective, budgeted and matched across compared variants; the current decision authorizes no sweep. An older event in a 1,000-record pool has only 3.2% inclusion probability with a 32-record uniform sample, so older sampling does not guarantee retaining every useful record.

### C2. Preserve topology and use bounded two-hop reach

Return typed nodes, directed timestamped event edges and shared identity relationships, not disconnected feature rows. Initial reach is **two hops from the target endpoints**, with up to **four eligible adjacent predecessor records per first-hop occurrence: two recent and up to two uniformly sampled older**. Expansion stays within the same relation; cross-relation mixing belongs to R processing. The second hop adds indirect user–computer relationships without unrestricted neighborhood growth. Encoder layer count is a separate D decision.

For a representation anchored at historical time s, recursively retrieved records precede s strictly. This chooses backward-time paths. A subgraph containing all records before target time t is another causal convention, but is not our selected historical-anchor convention. Root summaries use the prefix before t; historical-anchor summaries use their own earlier prefix. Do not describe the stricter rule as the only possible causal design.

Users and computers have disjoint neighbor types, so their ordinary one-hop common-neighbor intersection is empty. Preserve typed paths instead. The illustrative path Alice → PC-2 ← Bob → PC-7 has three edges between target endpoints; expansion from both endpoints can expose it within two-hop neighborhoods when its timestamps satisfy the selected cutoffs. Retrieval can traverse adjacency in either direction while preserving each event's original direction as data. Two hops are a justified starting reach, not proof that more distant activity is irrelevant.

| Bound | Calculation | Maximum record occurrences |
|---|---|---:|
| First hop | 2 relations × 3 scopes × (32 recent + 32 older) | 384 |
| Second-hop additions | 384 first-hop occurrences × 4 | 1,536 |
| Total before deduplication | 384 + 1,536 | **1,920** |

These bounds count record occurrences, not unique events, RAM or runtime. Deduplicate repeated retrieval of the same event identity while retaining its graph/path associations; repeated genuine actions with different event identities remain distinct. One further expansion at fan-out four would raise the occurrence bound to 8,064. Actual encoding/retrieval costs remain unmeasured and belong to F's feasibility budget.

### C3. Retain cumulative and rolling summaries

Maintain the following per relation and user/computer/pair scope, independently of record sampling:

| Summary | Defined retained information |
|---|---|
| Cumulative counts | All-prefix event count and counts by valid action |
| First/last seen | First and most recent eligible occurrence timestamps, with availability indicators |
| Distinct counterparts | Exact previously observed counterpart counts for user/computer scopes; pair recurrence is counted separately |
| Rolling counts | All eligible activity in the preceding 1 hour, 24 hours and 7 days; include the left boundary, exclude the scoring timestamp |

“All-prefix” starts at the available observed history, including warmup, and stops before the applicable scoring/anchor time. It never includes future records or unobserved lifetime activity. Every summary is read before a complete timestamp group's genuine events are committed. A thousand events over months and a thousand today remain distinguishable through cumulative and rolling information.

Basic counters update a fixed number of entries per event; their storage grows with observed entities/pairs. Exact distinct counts additionally require counterpart-membership tracking. They are useful retained information, not free storage or proved predictors. Cumulative counts reflect exposure/age as well as behavior, so large counts do not automatically mean normality. Summaries do not reconstruct discarded sequences.

The seven-day and cumulative/action/distinct summaries are M5 additions where M4 does not already provide them. Existing M4 preparation/artifacts stay unchanged; new derived features have separate versioned provenance. Full/pilot transforms remain separate and training-fitted.

### C4. Expose representations through the agreed paths

| Path | Inputs |
|---|---|
| S | Typed connectivity, identity equality, unwindowed recurrence/distinct-neighbor information and neighborhood structure |
| T | Calendar cycles, record ages, gaps/order, first/last-seen timing and windowed activity counts |
| C | Valid actions and permitted initial role/department attributes; action-specific summaries |
| R | Learned interaction across separately maintained relation representations |

IDs support equality/connectivity only: no predictive numeric/spelling inputs or learned global-ID vectors. Training-only vocabularies/transforms preserve missing and unknown categories. Histories and derived summaries remain reconstructable; shared mixed-relation state without faithful replacement/replay is excluded. Endpoint/time contrasts reconstruct all affected histories/features; relation replacement includes its derived inputs and consistent entity mappings. Detailed donor/sampler equations belong to E.

Calendar/age/count paths, sequence order, sampling and masks are included in ablation accounting. Earlier-history eligibility still uses timestamps when explicit T learning inputs are disabled. Residual statistical overlap is disclosed; no switch claims to remove every correlate of an aspect.

### C5. Boundary handling and portability

| Case | Selected handling | Portability |
|---|---|---|
| Weekend or inactivity gap | No age cutoff; Friday records remain eligible on Monday. Latest means latest occurrences, regardless of age. | General retention rule; example changes by dataset. |
| Busy burst | Separate recent/older quotas; summaries use the eligible prefix, not sampled counts. | General. |
| Equal-time or future records | Strict earlier-time filter; score a complete timestamp group before updates. | General; source timestamp precision and tie semantics are recorded. |
| Scope overlap | Target-pair events belong only to the pair scope; remainder scopes exclude them. | Selected scopes follow our graph mapping; other mappings need corresponding disjoint scopes. |
| New entity or empty history | Empty records, zero counts, missing elapsed values and availability masks; score without a fixed anomaly penalty. | General missing-history policy; feature schema varies. |
| Bipartite neighbor structure | Preserve types/direction and indirect paths instead of the empty user–computer common-neighbor intersection. | Specific to bipartite graphs; other schemas retain their own topology. |
| Recursive time boundary | Child records precede their historical parent anchor; no later record enters that anchored representation. | General selected convention, not the only valid temporal convention. |
| Identifier relabeling | Identity equality defines connectivity; stable event identity defines sample priority. Renaming endpoints preserves retrieval membership. | General; datasets supply their own stable event keys. |
| Retrieval limits/repetition | Enforce quotas/fan-out, return fewer available records, mask padding and deduplicate retrieval identities without collapsing genuine repeated events. | General mechanism; quotas are starting settings. |

Reuse the S/T/C/R controls across schemas. Adapt graph mapping, context fields and fixtures, and validate each new relation or domain.

### C6. Evidence and resulting pipeline

[TGN](https://arxiv.org/html/2006.10637v3), Appendix A.4.1, motivates retaining recent activity; its module ablations show depth/memory tradeoffs depend on architecture. [DyGFormer](https://arxiv.org/html/2303.13047v3), §4.1, uses first-hop histories and longer-sequence representations; [TGAT](https://arxiv.org/html/2002.07962v1), §3, supports temporal neighborhood aggregation. Our hybrid quotas/two-hop default are scoped engineering decisions, not optima established by those papers.

Toy checks covered the nine cases, 384/1,920 bounds, cumulative counts and the 8,064 comparison bound. Production checks and feasibility remain open. See `/private/tmp/check_gate_c_cases.py`.

[Gate E](#gate-e-approved) follows the retrieval output through scoring, contrast training and genuine state updates under M3. Changes to the objective or score require an explicit amendment.

<a id="gate-d-proposal"></a>
<a id="gate-d-approved"></a>

## 4. Gate D — Architecture and objectives (approved)

**Approval, 9 November 2026.** The owner approved the TGAT-inspired architecture, starting settings, sharing policy, common score and binary objectives proposed on 8 November. Evidence consists of source review and design reasoning. Independent review, implementation and validation remain open.

**Scope:** choose a starting encoder family, its adaptation to the agreed controls, fusion/scoring mechanism, objectives and bounded alternatives. E defines exact tensors, equations, sampling/gradient procedures and tests; F costs execution. Numerical architecture defaults below are starting settings, not optima.

### D1. Choose a TGAT-inspired, two-layer multi-view message-passing model

| Candidate | Suitability for A–C | Recommendation |
|---|---|---|
| [TGAT](https://arxiv.org/html/2002.07962v1), §§3.2–3.4 | Neighborhood attention, edge/time features and stacked temporal hops map directly to C's bounded backward-time retrieval. No persistent recurrent node memory is required. | **Starting family**, adapted for relation-separated S/T/C processing. |
| [TGN](https://arxiv.org/html/2006.10637v3), §§3 and 5.2 | Recurrent node memory offers historical compression, but a mixed memory complicates faithful dimension/relation replacement. Separate memories and replay are possible, not impossible. | Not the first design; keep as a possible later memory-focused comparison, not another initial architecture sweep. |
| [DyGFormer](https://arxiv.org/html/2303.13047v3), §4.1 | Long first-hop sequences and co-occurrence encoding are credible alternatives. Its first-hop representation and ordinary co-occurrence scheme need adaptation to our two-hop, bipartite, explicit-view contract. | Optional later external learned comparator in M6; not the initial encoder. |
| [GraphMixer](https://arxiv.org/abs/2302.11636), abstract | MLP mixing/neighbor pooling provides an efficient sequence-oriented alternative, but does not directly implement our two-hop message-passing organization. | Simplicity reference; no separate initial port. |

These are suitability judgments from desk research, not benchmark rankings. A generic static GCN/GAT without time handling is insufficient unchanged; an adapted temporal message-passing design is appropriate. We borrow the TGAT neighborhood-aggregation principle and time/edge handling, not its reported accuracy, exact implementation or a new-model novelty claim.

### D2. Concrete encoder organization

Use **two neighborhood message-passing layers**, one per retrieved hop, with **64-dimensional hidden representations and four attention heads** as initial defaults. Include residual connections, per-view layer normalization and a ReLU feed-forward block. Start without dropout to simplify deterministic mechanics checks. Attention performs learned neighbor weighting; two layers propagate second-hop information to the target endpoints.

Width is the number of coordinates in each hidden representation. The proposed encoder divides its width of 64 equally across four attention heads, giving each head 16 dimensions. Each head learns its own weighting of neighboring records. S/T/C separation comes from the distinct inputs and encoders described below. The heads can learn overlapping weighting patterns. Width 64 gives a concrete starting capacity and four heads allow several weighting patterns within that width. Both values remain configurable and their cost and usefulness require measurements on this task. [Multi-head attention formulation](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS2)

Maintain S/T/C processing separately within each relation.

- **S encoder:** only its typed topology, root/endpoint indicators and structural summaries; no calendar, elapsed or action/context fields.
- **T encoder:** temporal fields and temporal summaries on the same eligible graph; no action/role/department inputs or learned entity-ID vectors.
- **C encoder:** valid actions, permitted initial attributes and action-specific summaries; no explicit timestamp/age or positional-order encoding.

Each view has its own learned parameters. Session-S and device-S use the same structural encoder weights. The temporal encoder and contextual encoder each share weights across the two relations in the same way. A relation tag identifies which stream the encoder is processing. Its history and output belong to that stream.

Sharing reduces parameter count and lets both relations contribute to a common transformation. The tag lets that transformation respond differently to the streams. A shared encoder can still compromise between patterns that need different transformations. Use shared weights and tags as the starting design. Fully separate relation encoders are a bounded comparison for testing the sharing assumption. Keep the comparison on matched inputs and report differences in capacity and compute. F sets its scope and cost if included. Graph selection and masks can carry overlapping information, so interpret the view controls in terms of their documented input paths.

At each relation, preserve separate pair/user-remainder/computer-remainder summaries for each active view, then attach that view's prefix summaries. Current-event features follow the same S/T/C gates. No full-feature current-event vector bypasses a disabled branch. Before fusion, attention queries, normalization and feature transforms use only their own allowed view. A disabled view has no hidden alternate path through caches or an ungated head.

Represent historical nodes by entity, anchor time, relation and view. Recompute under the current checkpoint; caches are valid only for that exact checkpoint/input prefix. Do not merge embeddings for the same node at different historical times merely because its identity matches. Use observed records/summaries as persistent state; **no learned recurrent node memory** in the initial model. This makes checkpoint-specific reconstruction and complete replacement inspectable.

### D3. Use common cross-relation attention and one scoring head

For the target's relation, the gated current-event/own-history representation queries the other relation's active view/scope summaries through one cross-attention block. Keep multiple view/scope tokens rather than first collapsing the entire other history to one key: attention over a single key always has weight one and cannot learn query-dependent selection among records.

The shared feed-forward scoring head receives the gated current-event representation, both relation summaries and the cross-attention output. One hidden ReLU layer of width 64 produces one logit, converted by sigmoid to compatibility; anomaly score remains one minus compatibility. Direct access to both relation summaries also avoids relying solely on single-key attention in sparse cases. Empty history gives a masked zero contribution and explicit availability; never softmax over an all-masked set or add a fixed missing-history anomaly penalty.

**Both reference and proposed models contain this exact mechanism.** R training off removes only the auxiliary loss; it does not delete cross-attention or other-history access. Cross-attention is a chosen modeling mechanism, not itself our demonstrated contribution. Attention weights are not validated causal explanations.

The joint-processing comparator combines S/T/C inputs before message passing within each relation, retains the same histories, two-hop rule, summaries, fusion/scoring interface and objective options, and uses a declared comparable parameter allowance. Gate E specifies the matching tolerance and dimensions. Actual parameter counts and compute are reported with the comparison. Do not label it unchanged published TGAT: relation separation and our training/retrieval adaptations remain.

### D4. Keep binary contrast training; add no new task heads

Choose **binary cross-entropy on logits** for observed-versus-altered compatibility. Use stable logit-based evaluation of this loss. All active views receive event-task gradients through the common score; no independent S/T/C incident labels or extra prediction heads are introduced.

For each target, generate one valid event contrast per enabled S/T/C family and average the generated penalties, preserving M3's observed-positive term. A contrast invisible under the retained inputs is excluded/adapted with recorded eligibility, never counted as informative supervision. Changes in contrast count/difficulty are disclosed across feature ablations; the paired R-off/on variants use identical event contrasts and effort accounting. E fixes bounded failure/fallback behavior and exact normalization.

Proposed training adds M3's cross-relation binary contrast loss, with one eligible matched other-history replacement per target as the initial setting. Its observed-positive term is intentionally repeated, and is matched in auxiliary controls. Reference sets its auxiliary coefficient to zero; proposed uses a positive coefficient whose starting value and rationale are in Gate E. Empty auxiliary eligibility contributes zero auxiliary loss with counts; genuine event training/scoring continues.

Keep the approved same-relation auxiliary and shuffled-training controls and separately recorded inference disruption. No contrast, reconstructed feature or donor enters observed state. Retain one shared scalar score and the existing supervised-evaluator boundary.

**Do not add** reconstruction, relation-classification, InfoNCE/multi-negative softmax or adversarial-generator objectives to the starting model. They ask different training questions or introduce additional machinery and would confound the incremental R test. They are not inherently invalid alternatives. Likewise, no orthogonality penalty forces the views to be independent: A/B explicitly permit genuine overlap. The [link-anomaly paper](https://arxiv.org/html/2405.18050v2), §4, supports context-aware binary training and broader perturbations; it does not certify our cross-relation loss or probability calibration.

### D5. Bound the alternatives and record source limits

The initial architecture family is the above separated encoder, its already-agreed feature/objective variants and the matched joint comparator. Retain **mean neighbor aggregation in the same two-hop/view structure** as one named resource-triggered alternative if attention cannot meet F's measured limits. Invoking it requires a prospective recorded amendment and repeating matched comparisons, not quietly changing only a slow variant. No automatic TGN/DyGFormer/GraphMixer sweep is authorized.

The original [TGAT repository](https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs) provides a reference implementation; whole-repository code reuse rights were not established in this review. [DyGLib](https://github.com/yule-BUAA/DyGLib) advertises an MIT license and common implementations. No repository is vendored or executed here. F's reproducible implementation recipe pins the actual dependency/source revisions and notices; a public repository/license does not establish compatibility with our environment or protocol.

**Handoff to E.** [Gate E](#gate-e-approved) specifies the shared architecture, exact equations, training, controls and checks.

<a id="gate-e-proposal"></a>
<a id="gate-e-approved"></a>

## Gate E — Formal and experimental contract (approved)

**Approval, 9 November 2026.** The project owner approved the formal design, starting settings and comparison rules in this conversation. Independent technical review is pending. This gate explains how the model scores an event, how it learns, and how we’ll test the design. Read E1–E6 in order for the overview. Follow the equation links or open the detail boxes for the exact specification.

**Prediction** → find earlier activity → summarize each relation → compare the histories → score the event.

**Training** → score the real event and altered versions → measure the errors → adjust the model’s weights.

### E1. How the model scores one event

A **graph** connects users and computers through timestamped events. A **vector** is a list of numbers that describes an event or its history. **Learned weights** are the numbers the model adjusts during training to improve its predictions.

Say Alice connects a USB device to PC-7 at 10:00. The model reads earlier device and session activity separately. If it retrieves a device record from 09:40, that record brings a summary of its own neighbors from before 09:40. This is the second hop.

Within each relation, the model summarizes **structure (S)**, **timing (T)** and **context (C)** separately. **Attention** learns how much each earlier record contributes to that summary. The current event and its device history then use **cross-attention** to pick out relevant session information. A scoring layer combines the current event, both histories and the cross-attention result. Compatibility measures how well the event fits the learned patterns. If compatibility is 0.8, the anomaly score is 1 − 0.8 = 0.2. Higher scores mean more unusual events.

The **Temporal Graph Attention Network (TGAT)** gives us the idea of learning from earlier graph neighbors. The graph determines what evidence is available, Transformer attention learns what to emphasize, and our training loss tells the model what distinctions to learn. The separate S/T/C paths, separate device and session histories, and matched history-swap task are choices for this study.

[Encoder and scoring equations, input fields and dimensions](#gate-e-encoder-equations)

### E2. What we change in the training examples

For training, make altered versions of Alice’s event. Change the computer (**S**), move the event earlier (**T**), or flip the action (**C**). Rebuild any affected history. The extra **R** task keeps the event and its own history fixed and swaps the other relation’s history. Match the replacement on availability and approximate volume so the model has fewer easy clues.

Each search has a limit. With no valid event alteration, skip that event’s training loss. With no suitable history swap, skip only the extra loss. Record both cases.

<details>
<summary>Sampling rules, donor matching and failure cases</summary>

Use one valid contrast per enabled S/T/C family. A random computer with no eligible history could make the task trivial. A computer drawn from the eligible prefix has observed activity. It can still make an easy or plausible alternative. The related link-anomaly paper motivates perturbing endpoints, time and attributes. Our supports keep chronology and valid CERT actions. Varying the sampling support changes the task, so report shortcut and acceptance diagnostics along with counts. [Link anomaly detection, §§4.2–4.3](https://arxiv.org/html/2405.18050v2) · [Dynamic link prediction sampling study](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d49042a5d49818711c401d34172f9900-Abstract-Datasets_and_Benchmarks.html)

| Family | Candidate support and rebuild rule |
|---|---|
| S, endpoint | Hold the user, action, relation and time fixed. Propose a different computer observed in either permitted stream before t. Rebuild both contexts and all endpoint-dependent features. |
| T, time | Propose an earlier **observed training timestamp**. Require both endpoints to have appeared strictly before that proposed timestamp. Keep endpoints, relation and action; rebuild calendar, both contexts and elapsed/rolling features at the changed time. |
| C, action | Flip to the other valid action of the same CERT relation. Preserve the observed event's endpoints, time and initial user attributes. Recompute any action-dependent current input. |
| R, auxiliary | Keep the target and own context. Use a complete availability/volume-matched other-context from a different earlier pair. For the same-relation control the replacement is in the own slot instead. |

For S and T, visit a uniform random order of distinct candidates from the support (T checks endpoint availability at the attempted time). Try up to 16 per family; C has one attempt. For donors, try up to 32 distinct alternative pairs from the earlier prefix for each context requested. Derive random streams from the recorded seed, fit repeat, epoch, original event key, family/path and slot. Use a stable indexed candidate order plus seeded sampling without replacement, with separate randomness from model initialization and history-retention priority. Same input policy and seed give paired R-off/on fits identical event contrasts. R/same/shuffle donor draws share the candidate policy. Record empty support, exhaustion, rejected types, coverage and distinct valid contrasts separately. A cap hit leaves eligibility unestablished beyond the examined candidates.

Reject an alternative with the same canonical model-visible input as its positive after preprocessing and masking, before learned projections. Compare the fixed-order current vector and masks plus each view/scope input tree. At each anchor sort the child descriptions by their canonical feature tuples and compare as multisets, retaining multiplicities. Use the model’s encoded equality bits rather than the underlying IDs. This check detects identical visible inputs; distinct inputs can still lead to the same output. A raw ID difference alone cannot make a contrast visible. Even distinct input can be an observed or legitimate activity pattern. Treat synthetic labels as source labels for this task. Keep a label-free audit of observed collisions separate from sampling and count coverage by relation, family, split and history availability. With zero valid event contrasts, record the target as ineligible for the paired event loss, retain it in forward/replay and evaluation, and report the count. This defines the zero-denominator case of M3's eligible-target mean. In particular, a low-coverage ablation cannot support a claim of equal event supervision.

#### Donor support, replacement and shuffled-control failure rule

At cutoff t, draw a distinct donor pair already observed in either relation strictly before t. During training its evidence is warmup/training only. Build the requested donor relation at the **recipient's cutoff**, with the same C quotas and anchor rules and no time shift. Require a nonempty genuine context and nonempty replacement, identical three-scope availability, and identical volume bins per scope. For a scope with n prefix records, use bin floor(log2(1+n)). Thus 3 and 5 records both land in bin 2, while 0 and 1 cannot match. Use the same scope signature for both auxiliary controls. Matching exact counts or full timing/action profiles risks eliminating alternatives or removing the signal of interest. Unrestricted reassignment can let the model discriminate by empty history or volume alone. Audit residual differences in exact counts, recency, retained counts, missing attributes and contrast difficulty. Matching these bins does not establish equal difficulty or remove all shortcuts.

Map donor roots to recipient roots and other donor nodes to distinct typed local identities, preserving within-context equalities. Context attributes remain attached to their source records; the recipient's current attributes and untouched stream stay fixed. Rebuild scope features, anchor summaries and derived representations from the donor source. The role/department of a donor history user can differ from the target's own attributes. Audit this as a possible shortcut. The current model uses no cross-stream global-ID equality feature outside the declared pair roots. A future feature that compares non-root identities across streams needs a revised replacement rule. Compare remapped **visible** content to the recipient, and require distinct alternatives after remapping. Replacement is a read-only candidate view over the genuine prefix.

For the STC auxiliary comparison, require an eligible event loss, two distinct valid other donors (A and B, drawn in that order) and one valid same donor. For other R-on configurations use the same rule within the enabled views.

Requiring event-loss eligibility keeps R-off/on optimizer-step opportunities matched even if an entire block has no valid event contrast. Proposed scores genuine versus A in the other slot. Same-relation auxiliary scores genuine versus the same donor in the own slot. Shuffled training scores A versus B in the other slot. Apply the A policy to every shuffled event-loss input, including endpoint/time/action contrasts, using each input's own rebuilt cutoff and context. The genuine positive uses the same replacement in both losses. Reuse that replacement for the action flip, whose pair and cutoff are unchanged. Rebuild the donor plan for endpoint and time changes. Check visibility of the altered event against this shuffled positive too. Require matched event-contrast identities and counts for the shuffled comparison: on an altered path choose the first valid A that preserves the contrast; fail the matched-control check if that search exhausts.

Empty other context stays empty, a degenerate reassignment. Any nonempty path without a valid replacement, or any mismatch in the matched event contrasts, makes the **full** shuffled control unavailable under these settings. Log failures in preflight; a run with genuine fallbacks would be a separately approved partial-disruption experiment. This keeps genuine alignment from leaking silently into the named full shuffle. F must budget a pilot coverage check before allocating a full fit. A fit with no eligible auxiliary targets provides no evidence about the auxiliary objective. Qualify a full shuffled result only if the full fit ledger verifies every used path. If coverage prevents that comparison, review the control design before making a claim that depends on it. The same-relation and proposed fits keep all event training paths regardless of auxiliary eligibility.

For inference sensitivity, use a separate score-only pass on the frozen proposed checkpoint. Apply the seeded replacement policy to validation inputs using their replayed earlier observed prefix, and commit original observations. Keep unavailable cases genuine, report coverage and score differences over the matched subset and the whole split separately. Use no inference-disruption result for candidate selection.

</details>

### E3. How the model learns

The loss penalizes low compatibility for real inputs and high compatibility for altered inputs. Average the altered examples within each event so an event with three alterations carries the same total negative weight as one with a single alteration. Add the separately averaged history-swap loss with a starting weight of **0.5**. The reference uses **0** and still receives both histories.

**History advances after each complete timestamp group. Model weights update after a block of groups.** Only genuine events enter history. The pilot uses a fixed schedule. Full development uses validation data to choose from a list of saved model versions agreed in advance.

[Loss equations, optimizer, pseudocode and checkpoint selection](#gate-e-training-equations)

### E4. How we compare the models

Compare training with and without the R task. Remove S, T or C in turn, along with its matching training alteration. Compare separate S/T/C processing with joint processing. Two controls test whether a gain depends on how the histories line up. The same-relation control swaps the event’s own history in the extra task. The shuffled control replaces the other history throughout training and needs a valid replacement for every nonempty history it uses.

<details>
<summary>Comparison matrix and what stays matched</summary>

| Question | Comparison | What stays matched and what the result means |
|---|---|---|
| Does cross-relation training help? | R-off vs R-on within each of STC, TC, SC and ST | Same feature paths, graph, initialization, event contrasts, target stream and fit opportunity. Only the auxiliary objective differs. STC is primary. |
| Which explicit inputs matter with the others available? | STC vs each leave-one-out variant, within each R setting | Same retrieval, head layout, training opportunity and eligible-family policy. Removing a view also removes its targeted contrast family and may change auxiliary eligibility. This measures the combined design change. Frozen input masking can separately check reliance at inference, with a distribution-shift caveat. |
| Does separate S/T/C encoding help? | Full STC separated vs joint, at each R setting | Same raw inputs, retrieval, event and donor draws, fusion interface and objective. Test the organization of the encoder under the capacity rule in E1. Use one shared contrast ledger. Accept a contrast for this pair of encoders only if it changes the canonical visible input of both. Check each encoder before learned projections. The joint encoder preserves which S/T/C fields occur together on a record, while the separated encoder can see identical per-view multisets after those associations change. |
| Is the gain specific to alignment? | Full STC proposed vs same-relation auxiliary and shuffled training | Same auxiliary targets, coefficient, number of positive/negative examples, fit opportunity and head. Inspect contrast difficulty and require the shuffle coverage rule in E2. Inference disruption is a separate paired score sensitivity check. |

Use the 12 configuration identities approved in B as the comparison inventory for F to cost. A configuration, seed and checkpoint are different units. Record counts, coverage, nonfinite/failure checks and compute before comparing pooled AP under M3. Report pooled/per-relation support and performance, including missing-history strata. Keep separate the pilot's mechanics, full-development selection and M6's frozen comparisons. A change in AP alone does not identify the learned mechanism.

</details>

### E5. How we check what a test case changes

Use four separate flags to check what a synthetic test case changes. For example, a common action for Alice’s role can still be unusual just after a Logoff. That can trigger R while C stays clear. Keep all 16 flag combinations and record missing evidence as unknown. The model still gives one anomaly score.

<details>
<summary>Exact taxonomy rules, reference counts and unknown cases</summary>

Use explicit reference rules so we can tell which aspect a test case actually changed. For example, an unfamiliar pair can perform a familiar action for that user's role. An action can also be common overall but rare after a particular other-relation action. The probe rules keep those cases distinguishable. They describe one starting set of diagnostics for 5.5.

| Flag | Reference and flag-on criterion | Unknown when |
|---|---|---|
| S | In the target relation's strict prefix, both endpoints have each been observed but this directed pair has zero observations. | Either endpoint lacks that relation's prefix support. |
| T | For this user and relation, the source hour-of-week bin has smoothed mass below half the uniform bin mass (1/336). The reference covers 168 bins. | The user/relation reference has fewer than 32 observations or the clock bin is unavailable. |
| C | The action's smoothed mass given relation, initial role and department is below 0.10. This reference includes all pairs with those attributes. | Missing/unseen role or department, or fewer than 32 observations in the group. |
| R | Use the latest strictly earlier **pair** observation in the other relation. Group by the C variables and this earlier action plus its lag bin (up to 1h, over 1h through 24h, over 24h). Flag when the current action's conditional mass is less than half its mass in the matched C group over records with defined other-pair context. | The other context is missing, latest actions disagree at the same timestamp, required attributes are missing/unseen, or either reference group has fewer than 32 observations. |

The reference for T/C/R is a declared, fixed table for each synthetic fixture. For future descriptive CERT probes, construct tables on training observations only, with the R context extracted by strict prefix replay, and use those tables on later probes. Smooth an outcome of count k among N in a group with B possible outcomes as (k+1)/(N+B). Use B = 168 for T and B = 2 for C/R. A defined criterion that fails is flag 0. Unknown stays distinct from 0. These support floors and thresholds are descriptive starting rules. They make no false-alert, independence or calibration guarantee. Keep the probe flags out of model inputs, loss, score and checkpoint selection.

Under these definitions, suppose Connect has smoothed mass about 0.40 in a role's eligible device group and mass 0.002 after recent Logoff. It passes the C check but triggers R. Repeat the fixture with a different earlier action and equal base event attributes to isolate the alignment change. A time edit that also changes the R lag bin needs all flags recalculated. Record coupled cases explicitly. Maintain all 16 complete binary patterns plus unknown flags; toy constructions test consistency of the definitions. CERT occurrence and model response require separate evidence.

</details>

### E6. What we checked and what comes next

Nine groups of synthetic checks exercised the design, including same-time exclusion, loss averaging and all 16 flag combinations. Implementation still needs its own checks.

History size, model width, head count and the auxiliary loss weight are tunable starting settings. Validation and the matched comparisons test whether the model detects anomalies well and whether the extra training helps. [Tuning register](#tuning-register)

Gate F budgets a preflight, including a pilot check of whether enough suitable replacements exist for the shuffled control.

<details>
<summary>Correctness arguments, synthetic results and implementation checks</summary>

| Claim | Conditional argument and handoff |
|---|---|
| E-C1, strict causal inputs and replay | Assume fixed weights, vocabulary and seeds and correct prefix queries. Initially the state contains the permitted replay prefix. Every group reads it before any write. All record and donor cutoffs are strict; a historical child precedes its parent, which precedes the target. Committing only the genuine group establishes the next prefix by induction. 5.2/5.3 must compare indexed reads and chunked replay with an independent sequential oracle. This is input causality under fixed parameters and transforms. |
| E-C2, explicit view isolation | Fix the graph, anchor and allowed inputs. A branch is a composition of functions of those inputs, and a disabled branch is a constant zero at fusion. Perturbations solely on the disabled path cannot affect that forward pass. Retrieval, graph structure, masks and correlated fields can still transmit related evidence. 5.5 checks both direct isolation and coupled changes. |
| E-C3, finite contrast selection | Under a uniform permutation of finite support and a fixed validity predicate for a single draw, each acceptable candidate is equally likely to be first conditional on success within the cap, by symmetry. With N candidates, M valid and k examined, failure means all k were drawn from the N − M invalid candidates. Its probability is the number of such k-subsets divided by the number of all k-subsets, under the uniform-order assumption. Subsequent donor draws condition on earlier accepted donors. Stable bounded sampling needs an indexed support; resource bounds include history reconstruction and signature checks, which the candidate cap alone does not price. 5.2/5.4 verify support, repeatability, isolation and cost. |
| E-C4, masked weighting and loss | With finite scores and a nonempty valid set the max-shifted denominator is positive and the weights sum to one in exact arithmetic. The empty branch avoids the denominator. For a fixed block and data-only eligibility, linearity of differentiation makes each unnormalized gradient sum divided by its task count the gradient of that task mean. Clip and step after combining means. 5.3 checks numerical finiteness and chunk equivalence within documented dtype tolerances. |
| E-C5, taxonomy and interpretation | A complete assignment of four binary flags has 16 possibilities by the product rule. The explicit count fixtures below witness combinations for these probe rules only. The loss optimum in E3 concerns the weighted observed/generated source mixture. 5.5 checks preservation, unknowns and claim limits; empirical AP and future probability guarantees require their own evidence. |

**Design checks.** The synthetic cases below exercise the specification and its failure paths. Independent review, measured donor coverage, comparator parameter counts and implementation checks remain pending.

#### Synthetic check log, 9 November 2026

The nine groups passed using Python's standard library on fabricated inputs. The temporary oracle is `/private/tmp/adtg-gate-e-2026-11-09/check_design.py`. These checks become versioned implementation fixtures with their relevant issues.

| Check | Observed toy result |
|---|---|
| Attention | Weighted messages returned 6 versus 4 for the mean; empty, singleton, padding and permutation cases passed. |
| Logit loss | Naïve exponential overflowed at logit 1,000; the stable loss stayed finite at both signs. The 0.8/0.2 example returned 0.446287. |
| Block means | Separate task sums matched a finite-difference gradient within 0.00000001. Flat contrast and unweighted chunk means differed. |
| Replay | Two same-time events both saw two earlier rows. The next group saw four; stale batch-start state exposed only two. A shifted-time query saw its own single earlier row. |
| Sampling | Across all 24 orders of a four-item support with two valid candidates and a cap of two, each valid candidate was returned 10 times, with four explicit failures. |
| Donors | Coarse matching accepted 3 versus 5 records in a populated scope and rejected a missingness mismatch. Typed root remapping left source records unchanged. |
| Controls | Common eligibility required two distinct other donors and a same donor. An unavailable altered-time donor blocked the full shuffle in the fixture. |
| View routing | A C-only perturbation left the fixed-graph ST input unchanged; an active T perturbation changed the visible input. |
| Taxonomy | All 16 synthetic flag combinations and unknown cases passed. The C reference used 50 or 400 outcomes in 1,000 records; its two 500-record R strata allocated that action count entirely to one stratum. These are consistent marginal and conditional counts. |

</details>

<a id="gate-e-encoder-equations"></a>

### E1 technical detail — Encoder and scoring equations

Use scaled dot-product attention. Its weight compares a query (what the anchor is looking for) with keys (what each neighbor offers). Its output is the weighted average of value vectors. For example, with two projected scores differing by log 3, the weights are 3/4 and 1/4. A single neighbor gets weight 1. An empty list contributes a zero message. Mask before normalization, including the output bias in the empty case. Attention is the approved starting mechanism. A masked mean uses the same messages with equal weights and gives a simpler fallback if attention is too costly. The fixture distinguishes weighting from averaging and checks that neither can recover an absent neighbor. [TGAT, §§3.2–3.4](https://arxiv.org/html/2002.07962v1) · [Scaled dot-product attention, §3.2](https://arxiv.org/html/1706.03762v7)

#### Forward specification and tensor shapes

Let an input have current event e = (user, computer, time, relation, action, permitted initial attributes) and two relation contexts built by C. Use one root query per relation and scope, and one historical query per retained first-hop occurrence in its traversal context. The historical query is anchored at the observed edge and can use that edge's allowed attributes. Only its predecessor records and prefix summaries exclude that edge and its timestamp group. Use C's adjacency, scope and strict cutoffs. Each historical occurrence expands through both endpoints, with one shared four-record quota and a record adjacent to both endpoints counted once. Share the record payload across deduplicated occurrences while retaining path-specific incidence and cutoffs. Use the two relations in order [own, other] relative to the target.

| Feature path | Exact starting encoding |
|---|---|
| S | Binary typed incidence/equality for an edge's user and computer against its parent endpoints and target endpoints. Use separate indicators for the matching endpoint types and the three scopes. Include C's total and distinct-counterpart counts in prefix summaries. Preserve source user → computer direction in the ordered fields. |
| T | Sine/cosine pairs for seconds in the source day and fractional day in the source week. Use C's rolling counts and the ages of the first/last observations in each scope at the query cutoff. Supply child-to-parent age at each hop and preceding distinct-timestamp gap within the historical record's own pair and relation. Use a missing bit when a first/last or gap is undefined. Ages retain relative order without positional indices or arbitrary equal-time ranks. |
| C | One-hot valid action within the tagged relation and one-hot initial role and department for the represented user. Include both valid-action counts from C's prefix summary. Use a vocabulary from the training partition of the respective full or pilot namespace, with separate missing and unseen codes. |
| Shared metadata | One-hot relation and scope, valid-edge mask and view availability. Keep a fixed order for scopes and features. Raw IDs and event keys support equality, indexing and sampling only. Include no numeric ID, rank in sampled list, raw timestamp or recent/older bucket bit. |

Use log(1 + count) for counts and log(1 + seconds/3600) for nonnegative durations, with zero and a missing bit for undefined durations. Calendar time follows the prepared source convention. These fixed transformations limit scale differences and preserve the ordering of valid magnitudes. They introduce no fitted mean/variance and no assumption about timezone. Recompute derived features at each anchor. Relative time and first/last summaries belong to T, even when the count of records in a sample conveys indirect timing information. Enable exactly the features of the active views. Fit vocabularies from training only and freeze them. The causal claims below condition on these fixed transforms and parameters.

For an active view and each of the two layers, concatenate allowed anchor fields and its scope's prefix summary, then apply a learned affine projection to a vector x of width d. At layer 1 the anchor is the retained historical event. Each child message is an affine projection of its allowed fields, including edge-relative fields and its corresponding strictly earlier scope summaries, to width d. At layer 2 the anchor uses relation/scope and that root's prefix summary. Each message is an affine projection of the first-layer result concatenated with the record's allowed fields relative to the root, to width d. For child summaries use the child pair's disjoint scopes from C in fixed order [pair, user remainder, computer remainder]. For every first-hop anchor use all three summaries for its historical pair, in the same order. Tag the occurrence with the target scope it came from. Build the other-history payload from its own stream and rooted pair. Current action/calendar/role enter through the current-event vectors below, so the history payload can be swapped as a unit.

Write the anchor projection as $`x=Pf+b`$. Here f is the anchor’s allowed input list, P combines its features and b adds an offset. The projected message from neighbor i is $`n_i`$. For head j, use separate learned matrices to form the query, key and value:

```math
q_j=W_{Q,j}x,\qquad k_{ji}=W_{K,j}n_i,\qquad v_{ji}=W_{V,j}n_i.
```

Each of these vectors has h = d/4 coordinates, giving h = 16 at the starting width. The query and each key give a match score $`r_i`$ via a scaled dot product. Turn those scores into weights $`\alpha_{ji}`$ that sum to one over I, the set of valid neighbors. Subtract the largest valid score before exponentiating for numerical stability. The head’s output $`a_j`$ is the weighted average of the values. For nonempty I:

```math
\begin{aligned}
r_i &= \frac{q_j^\top k_{ji}}{\sqrt{h}},
\qquad M=\max_{l\in I}r_l,\\
\alpha_{ji} &= \frac{\exp(r_i-M)}{\sum_{l\in I}\exp(r_l-M)},
\qquad a_j=\sum_{i\in I}\alpha_{ji}v_{ji}.
\end{aligned}
```

Concatenate the four outputs and project to width d. Call this message A. For empty I set A to zero. Apply post-residual layer normalization (learned gain and bias, epsilon 0.00001, across this token's d coordinates) and a width-d ReLU feed-forward block:

```math
y=\mathrm{LN}_1(x+A),
\qquad
z=\mathrm{LN}_2\bigl(y+W_2\,\mathrm{ReLU}(W_1y+b_1)+b_2\bigr).
```

Layers have separate parameters; weights within a view/layer are shared across relation tags and scopes. Use d = 64 per view and zero dropout. S/T/C have separate weights and normalizers. A history slot is valid when its view is active and its scope has at least one prefix event. Hard-zero invalid slots after all affine/normalization operations. A populated historical anchor can use its residual when it has no child. A disabled branch produces zeros and availability zero. Cache reuse requires the exact checkpoint, candidate inputs, anchor, scope, provenance and view. Reuse no gradient-bearing activations across updates.

Each relation outputs nine ordered width-64 history slots (three views × three scopes), plus nine availability bits. For the current event, concatenate one affine projection per active view (width 64, zero for inactive) of its permitted current fields and relation tag, and include the three view bits. S gets typed endpoint roles; its event-specific evidence comes through graph retrieval. T gets calendar cycles. C gets action and initial attributes.

Project the concatenated current vector and flattened own slots/bits to a width-64 cross-attention query. Use the nine other slots as keys/values, with a learned width-64 slot tag added to each valid token before key/value projection. Apply the same four-head calculation and zero rule. The head concatenates current vector (195), own and other flattened slots with bits (585 each), cross result (64) and an any-valid-other bit, for 1,430 inputs. Call the concatenated head input $`h_{\mathrm{score}}`$. The first learned matrix W and offset b form a 64-coordinate hidden vector after ReLU. The learned vector w and scalar offset c turn it into one raw number g, the logit. Convert g to compatibility p and anomaly score s:

```math
g=w^\top\mathrm{ReLU}(Wh_{\mathrm{score}}+b)+c,
\qquad p=\frac{1}{1+\exp(-g)},
\qquad s=1-p.
```

Evaluate the score as sigmoid(−g), which is mathematically equal to 1 − sigmoid(g). For g = 0 the score is 0.5. At extreme logits the finite-precision score may tie. The evaluator keeps its approved tie handling.

**Joint comparator.** Concatenate S/T/C fields before projection in each layer and use one mixed encoder per relation context, shared across relations as above. Project each mixed scope output to three width-64 tokens using one shared affine map, retaining the common nine-slot interface and head. Mask all three when the scope is empty. Those three tokens are mixed readouts. Use the same full-input current projection and feature set as the separated model. Compare total instantiated trainable parameters before any fit. Choose the width divisible by four in [32, 192] with the smallest absolute count difference from the full separated model, breaking ties toward smaller width. Require within 10% for a capacity-matched claim. If the tolerance fails, record actual capacity and compute and label the comparison capacity-unmatched. Equal parameter counts still leave different inductive biases and costs. Measure both. Zeroed ablation branches retain their declared tensor layout, and the comparison reports effective active capacity as well.

<a id="gate-e-training-equations"></a>

### E3 technical detail — Loss and training procedure

For logit g, let softplus(g) = max(g, 0) + log(1 + exp(−abs(g))), computed with a stable log1p operation. The loss on an observed input is softplus(−g); for an altered input it is softplus(g). Each event's altered examples share one unit of weight:

```math
\ell_{\mathrm{event}}(e)=
\mathrm{softplus}(-g_e)+
\frac{1}{m_e}\sum_{j=1}^{m_e}\mathrm{softplus}(g_{ej}),
\qquad m_e>0.
```

Average over targets with at least one valid event contrast. Average auxiliary loss independently over common eligible targets, using the same two-term form with one replacement and the repeated positive. A term with no eligible targets is zero. Auxiliary eligibility requires event-loss eligibility, so a block with zero eligible event targets advances state without an optimizer update in both variants. The objective is normalized within each update block; differently sized blocks need not have the same effect on an epoch’s optimization trajectory.

Write the two within-block target means as `L_event` and `L_aux`:

```math
L_{\mathrm{block}}=L_{\mathrm{event}}+\lambda L_{\mathrm{aux}}.
```

The reference uses auxiliary weight 0. Start the proposed and matching auxiliary controls at **0.5** so an eligible-target mean for the new task contributes half its numerical value to the total. This sets the loss scale. Gradient norms, contrast difficulty and usefulness can differ. Track those separately before changing the weight. For observed compatibility 0.8 and altered compatibility 0.2, the event loss is about 0.446. With an identical mean auxiliary loss the total is about 0.669.

This formulation preserves M3's paired binary objective. A flat average over altered rows gives a target with three valid alterations three times the negative weight of one with a single alteration. Ranking or multi-way softmax losses answer different training questions. The binary objective admits a limited interpretation: at a fixed visible input with positive and negative objective masses a and b, minimizing −a log p − b log(1−p) over p gives p = a/(a+b) when a and b are positive, by setting the derivative to zero and using strict convexity. At a pure source the infimum is approached at the boundary. These masses depend on sampling, weights and auxiliary eligibility. A fitted restricted network only approximates this objective. The derivation concerns observed versus generated source membership. Attack probability would require a different target population and evidence. [Logistic discrimination with artificial noise](https://proceedings.mlr.press/v9/gutmann10a.html)

Use AdamW with constant learning rate 0.001, decoupled decay 0.0001 on weight matrices only, betas (0.9, 0.999), epsilon 0.00000001 and a global gradient-norm clip of 1 before stepping. Initialize affine matrices with seeded Xavier uniform, biases at zero and layer-normalization gains at one. Paired runs with the same architecture start from the same saved initial weights. This is a starting setting for reproducibility and bounded updates, with stability and cost to measure. [AdamW](https://arxiv.org/abs/1711.05101) · [Xavier initialization](https://proceedings.mlr.press/v9/glorot10a.html)

#### Training and checkpoint procedure

Pack consecutive complete timestamp groups into logical blocks of up to 256 targets, allowing an oversized group its own block. Use chunks of at most 32 targets for gradient memory; F can lower the chunk ceiling without changing logical block membership. Keep weights fixed within a block. Sum unnormalized gradients separately for the event and auxiliary target sums, then divide by their actual block eligibility counts and combine with the auxiliary weight. This permits one chronological pass and two gradient buffers. Match optimizer step boundaries across compared variants and disclose any blocks with neither term. Use frozen vocabularies; each epoch resets the history and replays warmup without scoring loss.

```text
for each epoch within the declared limit:
    reset observed history and replay genuine warmup
    for each chronological block of whole timestamp groups:
        hold weights fixed and clear the two gradient sums and counts
        for each complete timestamp group:
            for each chunk in canonical order:
                read the same pre-group history
                build genuine and altered inputs at their permitted cutoffs
                score and add each eligible target's loss gradient to its task sum
            commit the group's genuine observations
        if a task is eligible:
            form the two task means (zero for an empty task)
            add event gradient and weighted auxiliary gradient
            check finite gradients, clip once and apply one AdamW step
    save the completed checkpoint at a predeclared candidate epoch
```

The state must support historical reads for time contrasts; a counter from the current prefix cannot answer a query at an earlier timestamp. Group boundaries depend on timestamps/counts alone. A later group in the same block sees earlier genuine groups. TGN shows the distinct hazard of using batch-start memory for later interactions; this design batches weight updates while retaining a fresh causal prefix for each group. Gradient accumulation preserves this block's objective in exact arithmetic. A step after every timestamp would implement a different optimization schedule. [TGN, §3.2](https://arxiv.org/html/2006.10637v3)

The pilot uses the last scheduled complete checkpoint for mechanics and cost. Full development evaluates only the completed checkpoints declared in F.

An external runner resets and replays the full warmup/training prefix with frozen weights, then computes pooled AP on complete validation. Select highest defined pooled AP among admissible checkpoints for each configuration, breaking exact ties toward the earlier epoch, then predeclared candidate order. Under M3, selection requires both incident-positive and background observations in complete validation, and defined pooled AP.

Stop at the declared cap or abort on nonfinite results, invalid replay/coverage or resource breach; log all attempts. No metric-driven patience is added in M5. M6 owns fair tuning and final freeze. M3 governs final frozen test replay.

<a id="gate-f-proposal"></a>
<a id="gate-f-approved"></a>

## Gate F — Preflight and measured run budget

**Approval, 9 November 2026.** The project owner approved the 8-hour local preflight in this conversation. Gate E supplies the model and comparisons. Later run limits and any cloud spending require a separate decision based on measurements.

1. **Compare the CPU and the Mac GPU on the same short workload.** Measure elapsed time and memory. Time history lookup and replacement searches separately from the model calculations so we can see where a GPU helps.
2. **Check replacement-history coverage.** Replay part of the pilot’s training stream and check whether the shuffled control can find the histories it needs. Record gaps and how much of the stream was checked.
3. **Use the measurements to propose the rest.** Start the next budget with the full-input reference and proposed model, then the two auxiliary controls. Cost the remaining eight configurations separately. Keep cloud GPUs as an option if the local choices prove too slow and GPU computation is the bottleneck.

**Preflight ceiling: 8 active run-hours total.** Pilot fits, full-development fits, validation evaluations, diagnostics, retries for later runs and cloud spend will get their own limits after the measurements.

<details>
<summary>Preflight schedule, fair comparison and resource limits</summary>

| Phase | Work | Ceiling |
|---|---|---:|
| Runtime and fixtures | Check the isolated runtime on both devices. Exercise representative model paths on synthetic inputs and check forward, backward and reload behavior. | 2h |
| Matched profiles | Profile the full-input reference and proposed model on identical training-only blocks across CPU and Mac GPU. | 2h per device, 4h total |
| Replacement coverage | Run the fixed-pilot training sampler with seed 42 and its declared warmup. Record covered and failed paths. | 2h |
| **Total** | One active worker, including setup checks, data loading, replay, failed attempts and saving the profile. | **8h** |

The local machine has an Apple M3 Pro, 11 CPU cores, 18 GB of unified memory and macOS 26.6.2. The starting environment is isolated CPython 3.14.5 and PyTorch 2.9.1, with the verified M4 data and evaluation package versions where compatible. Verify imports and record the resolved package versions. Compare CPU and Apple's Metal GPU backend, called MPS in PyTorch, in float32. Start with four CPU intra-op threads and one inter-op thread on both. Keep automatic fallback from MPS to CPU disabled so an unsupported operation is visible. Record backend limitations and numerical differences on fixtures before timing the full path. Synchronize MPS around timed sections so elapsed time includes completed GPU work. [PyPI release files](https://pypi.org/project/torch/2.9.1/#files) · [PyTorch MPS](https://docs.pytorch.org/docs/2.9/notes/mps.html) · [MPS synchronization](https://docs.pytorch.org/docs/2.9/generated/torch.mps.synchronize.html)

Use whole Gate E blocks starting near 5%, 50% and 95% of the full training stream, with up to 4,096 targets per window except when a single complete block is larger. Match the prefix, inputs, contrast plan, initial weights, chunk size and number of updates between devices. Alternate which device runs first across windows. Use the same warmup procedure and restore the genuine earlier prefix before each timed sample. Use disposable weights and training-only data for forward, backward and frozen scoring. Check the same-path scores, losses and gradients against CPU on fixtures under a tolerance written before profiling. When a device fails or hits its cap, report the failure and compare only windows completed on both devices. Record the missing windows.

Measure end-to-end seconds per target and record replay, retrieval and donor search, model computation and transfers, and I/O separately. Report sampled process-tree resident memory and, for MPS, driver-allocated memory separately because the Mac uses shared physical memory. Stop a phase when its time ceiling is reached, measured process-tree RAM or MPS driver allocation reaches 8 GiB, new storage reaches 8 GiB, or free disk falls below 15 GiB. Log failures and partial results. Keep all CERT data and data-bearing outputs local. The preflight uses no validation candidates or held-out data.

</details>

<details>
<summary>Coverage, cloud option and the next budget decision</summary>

**Coverage.** Audit the fixed pilot training stream in chronological order within the 2h allowance. Count eligible event contrasts, common auxiliary targets and shuffle failures by relation and input path, including changed endpoints, timestamps and actions. Report how many paths were examined and whether the scan reached the end. A failed required path disqualifies a full shuffle under Gate E. A partial scan can reveal failures and help estimate cost. Full coverage still requires every required path to be checked on each eventual run.

**Cloud.** Keep a CUDA cloud GPU as an optional later benchmark if the local profiles show substantial time in GPU-suitable model operations. Compare a representative synthetic workload first and record end-to-end speed and cost. Any rental needs a separate budget. Running real CERT data remotely requires revisiting the recorded local-only data-use decision first. [CERT data-use decision](../data/02-2-Access-and-Selection.md#source-access-and-credibility)

**Next decision.** Report the paired timings, memory, unsupported operations, donor coverage and the dominant cost. Estimate later runs from measured per-target times for training, replay and scoring, multiplied by their respective split counts. Add I/O, checkpoint and retry allowances explicitly, and report a range across profiled windows. Then propose the backend, run matrix, seeds, epochs, validation exposure and separate ceilings for pilots, full development, diagnostics and repairs. Keep compared runs on the same chosen backend and preserve M3 split, replay and selection rules. Keep the preflight ledger and record all later evaluation exposure, including failures. The preflight numbers establish estimates with stated limits. They do not certify full-run throughput or donor coverage.

The [5.6 preflight record](05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results) contains the matched timings, pilot donor audit and cost estimates. Later budgets and any shuffle design change require a separate decision.

</details>

## 5. Work through decision gates

Each gate records decisions and can be revisited as evidence changes. Mathematical reasoning and 5.5 review run throughout.

| Gate | Work and required output | Pass condition |
|---|---|---|
| **A — Requirements and earlier decisions** | Review section 1, scientific question, input/output meaning and M1–M4 reuse. List disputed rules with consequences. | Owner/reviewer agree what is required, open and operative; no hidden prerequisite. |
| **B — Controllability and taxonomy** | Define S/T/C/R operationally, information paths, allowed interactions, learning signals and representative combination probes. | Each intended comparison has a meaning and an isolation/preservation check; overlap and unknowns are explicit. |
| **C — Retrieval and representation options** | Compare recency/long-history summaries, sampling, graph reach, memory and relation separation. Use hand-worked event histories. | Explain retained/lost information, causal validity and expected cost; no arbitrary limit treated as optimal. |
| **D — Architecture and objective decision** | Desk-review a small shortlist: simple reference, plausible published temporal/message-passing alternatives and required adaptations. Compare separate versus joint processing. | Select a justified starting design and bounded alternatives; identify what can only be resolved by later experiments. No model fit is authorized by this desk review. |
| **E — Formal and experimental contract** | Specify objects/dimensions, equations with reasons/examples, pseudocode, sampling support/fallback, losses, state transitions and claim obligations. Define controls, ablations, probe coverage and selection/stopping policy. | The design can be implemented and falsified; every comparison states what changes and what remains matched. |
| **F — Run priorities and resource budget** | Compare local CPU and GPU costs and check donor coverage within the preflight ceiling. Set later run limits from the results. | Preflight scope is bounded. The remaining run budget follows measured costs and coverage. |

**Gate status:** The owner approved A–F. F approves preflight only. The remaining run limits await its results. Independent technical review tracks the assumptions, fairness and arguments separately from the owner's design approvals.

Record the question, alternatives, rationale, decision status, assumptions, checks, downstream impact, date and reviewer. Keep conditional proofs and claim identifiers with the relevant method. Follow the [evidence standard](../DOCUMENTATION.md#mathematical-specification-and-evidence).

## 6. Configure and tune the model

The **tuning register** separates agreed starting values, proposed defaults and open decisions. A **search candidate** is a valid setting explicitly chosen for a budgeted comparison.

<a id="tuning-register"></a>

### Current settings

| Setting | Current value and status | Meaning and constraint |
|---|---|---|
| Recent and older quotas | 32 each, agreed in C | Independent nonnegative integer counts per scope and relation. Older samples are drawn without replacement after excluding the recent records. |
| Retrieval reach and expansion | Two hops, up to two recent and two older predecessors per first-hop occurrence, agreed in C | The two expansion quotas are independent nonnegative integers. Every child precedes its parent anchor. Derived record bounds follow from the quotas and scope count. |
| Rolling windows | 1 hour, 24 hours and 7 days, agreed in C | Positive, distinct durations. Changing a window rebuilds its affected prefix summaries and any fitted transform that uses them. |
| Encoder depth | Two layers, approved starting setting in D | One message-passing layer per retrieved hop in the proposed design. A change must specify what graph reach the resulting encoder uses. |
| Hidden width and heads | 64 dimensions and four heads, approved starting settings in D | Positive integers. For an attention block with equal head sizes, its width is divisible by its head count. This gives 16 dimensions per head in the starting encoder. |
| Scoring width and dropout | Scoring width 64 and dropout zero, approved starting settings in D | Keep scoring width separate from encoder width. Dropout is a probability in [0, 1). |
| Training contrast counts | One per enabled event family and one eligible auxiliary replacement per target, approved starting settings in D | Count valid contrasts separately from attempts. E specifies eligibility, attempt limits and fallback. Matched variants share the relevant policies. |
| Auxiliary weight (`aux.weight`) | 0 for reference under M3; 0.5 approved as the starting value for R-on and its controls in E | Nonnegative. Match the positive value across auxiliaries. A weight change requires a fresh fit. |
| Encoder/fusion numerics (`encoder.norm_eps`, `encoder.ffn_width`, `joint.width`) | E sets epsilon 0.00001, FFN width equal to encoder width, joint width chosen by the 10% parameter rule | Positive epsilon; positive integral widths; encoder and joint widths divisible by attention head count. Shape changes require a fresh fit. |
| Sampler (`sampler.event_attempts`, `sampler.donor_attempts`, `sampler.volume_bins`) | E sets 16 endpoint/time attempts, one deterministic action attempt, 32 donor attempts and log2 count bins | Positive attempt ceilings. A policy change changes coverage, invalidates sampler plans and requires a fresh fit for that policy. |
| Optimizer (`optim.lr`, `optim.decay`, `optim.betas`, `optim.eps`, `optim.clip_norm`) | AdamW with the E3 starting values; constant schedule | Positive learning rate, epsilon and clip; nonnegative decay; both betas in [0, 1). Fit variants under matched settings. |
| Update schedule (`train.block_targets`, `train.chunk_targets`, `train.candidate_epochs`) | E sets 256 logical targets and 32 per memory chunk. F sets candidate epochs and ceilings. | Positive integral sizes; preserve whole-group semantics. Chunk size changes memory only within verified numerical tolerance; changing logical blocks changes the fit. |
| Taxonomy probes (`probe.min_support`, `probe.thresholds`, `probe.lag_bins`) | E sets a 32-row support floor and the E5 thresholds/lag bins | Positive integer support, thresholds in (0, 1), increasing positive lag boundaries. Version probe tables separately; these values do not enter training or selection. |

Declare variants by their relation sharing, aggregation, view and objective settings. Record sampling seeds and fit seeds separately. F budgets trials under M3’s chronology, label, split and evaluation rules.

### Add a setting when its gate or issue defines it

1. Give it a stable configuration name and a source decision. Record its meaning, units/type, default, decision status, valid values, dependencies and the variants it applies to. Keep independent controls separate, such as recent and older quotas or encoder and scoring widths.
2. Record the affected data/features, cache invalidation, checkpoint compatibility and required reruns. Resolve and validate the complete configuration before a run, including defaults and dependent constraints. Save it with the checkpoint, preprocessing and data identities, seed and trial record.
3. State the comparison question and what stays matched. E defines the precise controls and selection rule. F costs and bounds the candidate set, fit attempts and checkpoint evaluations. The implementing issue links to its setting and records the validation and actual resolved value. Update this register when a later gate or issue adds, revises or retires a setting.
4. Carry the register and cumulative trial record into M6. Record any search change prospectively, with its reason and affected comparisons. Matched R-off/on trials use the same settings for the components under control. M6 gives all required methods their agreed tuning opportunity and selects on full validation pooled AP under M3.

A changed retrieval policy requires rebuilding affected retrieval artifacts. A saved model can be rescored for a separately labelled sensitivity check. A comparison of trained policies fits under each policy. A changed width or head count receives a fresh fit for the architecture comparison, even when some tensor shapes happen to match.

Measure retrieval, encoding and memory separately if resources are the problem. A missing dependency in a toy case first calls for checking the retrieved evidence and learning signal. A contrast shortcut calls for inspecting the contrast distributions before spending trials on capacity. The zero-positive pilot supports mechanics and cost checks. Validation guides performance selection, and the held-out test evaluates the reviewed frozen configuration.

### Development limits and evidence

Cost the smallest set of comparisons that answers the scientific questions. Keep fixture checks, pilot stability, full-development readiness and M6’s final tuned comparisons separate.

The fixed pilot has zero positives. Use it for mechanics and cost on a predeclared schedule. Log full-validation exposure, including failed attempts and evaluated checkpoints. Preserve M3’s split membership, training-only preprocessing and held-out test boundary.

[Gate F](#gate-f-approved) budgets preflight only. Set epochs, checkpoints and other run limits from the results before further runs. M6 receives the full cumulative record, including earlier M4 exposure.

## 7. Reconcile issues and define completion

Keep the existing six GitHub issue identities for now; do not let their numbering dictate reasoning order:

- **5.1:** requirements, decision gates and eventual implementation-ready contract.
- **5.2–5.4:** provisional implementation packages for histories/sampling, reference/training and objective/controls.
- **5.5:** formal review, taxonomy and correctness planning starts now with A/B and continues through implementation.
- **5.6:** complete readiness evidence and handoff, after the revised run matrix is agreed.

The old numerical handoffs in those issue records are historical. The local issue documents link to the approved design and preflight. GitHub issues summarize the current status and retain the earlier plan for reference.

**5.1 finishes when:** Gates A–F have recorded decisions/review, the design and core arguments are implementable, unresolved alternatives are bounded, applicable protocol amendments are synchronized, and resources/responsibilities/issue dependencies are explicit. This temporary plan alone does not finish 5.1.

**M5 finishes when:** the agreed variants and diagnostics are implemented; causal/isolation/loss/replay and failure checks pass; the revised pilot/full-readiness matrix has actual evidence; checkpoints repeat in a fresh process; costs and cumulative trials are recorded; no required correctness or feasibility gap is deferred to M6; and human review/acceptance is recorded. Detection gains are not an acceptance requirement.

M6 owns fair tuning of the classical and learned models, review of the freeze and held-out testing. Reconcile interface or protocol changes before M6 integration. Independent M6 preparation can proceed. M7 consolidates claims and M8 owns cross-machine reproduction.

<a id="prior-work-review"></a>

## Existing foundation and verification record

Reuse [M1's research/hypothesis](../milestones/01-Research-Foundations.md), [M2's data findings](../milestones/02-Data-Feasibility.md), [M3's current protocol](../milestones/03-Study-Design.md) and [M4's completed implementation/evidence](../milestones/04-Pipeline-and-Baselines.md). M4 supplied prepared data, baseline adapters, evaluator, provenance and replay guards; neural control and targeted dimension-learning checks still need specification and implementation. No new defect or missing implementation prerequisite was established by this reset. M1/M2 final review records, required instructor approval and the practical-usefulness criterion remain separately tracked.

**Gate update, 8 November:** recorded the owner's Gate A and Gate B approvals, including the complete 16-option priority table. Gate C's agreed retrieval/representation, cumulative summaries, nine handling rules and portability limits were recorded as decisions. D was awaiting approval at that point. Independent technical verification remains separate. Source review and documentation only. No packages installed, source code changed, fits run, held-out records read, GitHub issues edited, commits made or independent acceptance claimed. Checks passed: all 52 Markdown files through `python3 tools/check_docs.py --self-test`, local links to/from affected files, exact backup equality against the prior Git version, and `git diff --check`. At that stage, no new equations required visual publication checks.

**Gate D update, 9 November.** Recorded architecture approval and starting settings. Documentation and link checks passed.

</details>

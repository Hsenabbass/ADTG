# Milestone 3 — Main study protocol

**Status:** Complete as a design milestone. Project-owner agreement: 4 November 2026. **Protocol:** `03-Main-2026-11-04` (unchanged). **Documentation updated:** 7 November 2026.

This is the authoritative study protocol and main M3 team report. It defines the agreed experiment; it certifies no implementation or detection result. Individual independent reviewer names were not recorded. Instructor approval of the course constraint remains separate.

## Goal and reading route

**Question:** Does explicitly learning compatibility between an event and earlier activity of another relation improve anomaly detection?

[M1](01-Research-Foundations.md) supplied the hypothesis; [M2](02-Data-Feasibility.md) selected CERT r5.2. M3 defines a fair experiment before implementation. Existing methods already combine relations, so neither novelty nor benefit follows from using typed inputs.

| Issue | Goal | Detailed contract |
|---|---|---|
| 3.1 | Define targets, available information, chronology and partitions. | [Task and splits](../protocol/03-1-Task-and-Splits.md) |
| 3.2 | Define learning, comparisons and measurements. | [Training and evaluation](../protocol/03-2-Evaluation-and-Comparisons.md) |
| 3.3 | Make components exchange data and results consistently. | [Interface](../protocol/03-3-Interface-Spec.md) |

**Read in order:** choose targets → restrict information → divide the stream → train and replay → compare models → measure results → save evidence.

**Running example:** Alice logs into PC-9 at 09:00 and connects a device there at 09:07. All examples below are illustrative, not experiment results.

## Step 1 — Choose the events and interpret their labels

Represent each action as a directed **user → computer** event. Keep user/computer identities separate and repeated actions as separate rows. Score all four actions, both relations and new entities; retain background rather than balancing evaluation artificially.

| Relation | Source | Actions | Full-collection events | Matched incident observations |
| --- | --- | --- | ---: | ---: |
| `SESSION_EVENT` | `logon.csv` | Logon / Logoff | 1,810,070 | 848 |
| `DEVICE_EVENT` | `device.csv` | Connect / Disconnect | 836,984 | 2,452 |
| **Total** | Both | Four actions | **2,647,054** | **3,300** |

These M2 counts cover the full collection, not a split: 2,000 users, 2,004 computers, 447 device users, 97 represented incident instances out of 99, across four scenario templates. Ordinary activity and incidents are synthetic.

An answer-key match identifies an incident observation, possibly preparation. An unmatched row is background under that convention, not verified benign activity. Join labels by `(relation_id, raw_id)` and verify timestamp/user/computer; preserve multiple incident and scenario memberships without duplicating scores. Do not label an insider's whole history or an entire incident interval. Training/history can contain incidents; labels must not select a “clean” prefix or remove observed records.

<a id="taxonomy-keep-all-16-combinations-available"></a>

### Four investigative dimensions, one detector score

S means unusual structure, T unusual time/frequency, C unusual action/attribute compatibility, and R unusual alignment with another relation's earlier activity. Four binary flags give 2⁴ = 16 formal patterns: ∅; S/T/C/R; ST/SC/SR/TC/TR/CR; STC/STR/SCR/TCR; STCR.

Keep all patterns. An unfamiliar computer pairing can carry a familiar action/role, so structural abnormality has not been shown to imply contextual abnormality. Counting patterns establishes neither independence nor their occurrence/identifiability in CERT. ∅ does not prove benign behavior; incident labels do not supply these classes. M5 defines probes and checks preservation/coupling. Any later exclusion needs explicit definitions, assumptions and reasoning/evidence; absence in a small sample is insufficient. The detector still produces one score, not 16 classes or four explanation scores.

## Step 2 — Define what one score may use

An event is $`e=(u,v,t,r,x)`$: user u, computer v, time t, relation r and allowed current attributes x. Current inputs are action, source-calendar time and initial December 2009 role/department. Earlier graph activity supplies counts, elapsed times and neighborhoods.

Exclude later directory snapshots, psychometrics, decoy metadata and `file_tree`. The latter embeds identity, does not change per device user and cannot identify a physical USB drive. IDs identify connections; their spelling/numeric order is not predictive information. Preserve missing attributes and a defined new-node state. Source timezone is unknown; availability of recorded fields at event time is a replay assumption, not a verified collection-delay guarantee.

**Strictly earlier history** means timestamps less than t, separated into same-relation and other-relation contexts. Record any scope, lookback or sampling limits and match them between proposed/reference models. Do not import later M5 choices into this protocol.

Sort by `(timestamp, relation_id, action_id, raw_id)`, comparing raw IDs in fixed locale-independent lexical order. Codes: session=0/device=1; Logon=0/Logoff=1/Connect=2/Disconnect=3. Invalid timestamps/actions or duplicate event keys fail validation.

For every complete timestamp group: **read earlier state → form all scores/losses → commit genuine events in canonical order**. Optimize only during training after scores are formed. A 09:00 Logon and 09:00 Connect cannot see each other; a 09:07 event can see both. Multi-time batches process groups sequentially. Oversized groups can be chunked against unchanged earlier state, with commits delayed until completion.

The six elapsed features cover user/computer/pair × session/device. For scope a and relation r, find the latest earlier matching time, then subtract:

```math
\Delta t_{a,r}=t-\max\{t' : t'\lt t,\ e'\text{ belongs to scope }a\text{ and relation }r\}.

```

Here e′ is a matching observed event and t′ its time; values are seconds. Alice's 09:07 Connect has pair-session elapsed 420 seconds if the 09:00 Logon is the latest. No matching history means missing elapsed plus a false availability indicator, not an observed zero gap. Record count scopes/windows and fit scales, imputations and category vocabularies on training only, with missing/unknown categories.

Every target remains scoreable with a defined empty context and indicator; no fixed anomaly penalty is added for missing other history. Skip unavailable cross contrasts, retain event-loss training and evaluation, and report availability/eligibility strata. Distinguish no observed history from history excluded by retention. Synthetic examples, future events, completed-day totals, final session durations and incident labels never enter observed history. Retain genuine incident-associated history.

## Step 3 — Divide development from final evaluation

Warmup initializes history without parameter/preprocessing fitting: **[2010-01-02 00:00:00, 2010-01-09 00:00:00)**. It is not guaranteed clean or sufficient for every entity.

After removing warmup, let N be the remaining combined-stream event count. Round cumulative boundaries upward:

```math
b_1=\lceil0.70N\rceil,\qquad b_2=\lceil0.85N\rceil.

```

Advance each boundary to the end of its timestamp group. The result is approximately 70% training, 15% validation and 15% test **by events**, not days or separate users/relations. Reject empty partitions and record exact membership/counts/dates.

| Partition | What changes | Purpose |
|---|---|---|
| Warmup | Historical state only | Supply earlier context |
| Training | Parameters and training-fitted preprocessing; causal history | Learn the model |
| Validation | Causal history only | Select settings/checkpoints through evaluator metrics |
| Test | Causal history only | Evaluate frozen choices |

Version a local manifest before model-guided exploration: source hashes, protocol/order, warmup/boundaries, counts and complete membership. Development loaders exclude test events/annotations. Preparation may verify holdout integrity, not use its behavior to choose models/features. M2's collection-wide label inspection for dataset selection is prior exposure, so the holdout protects subsequent selection. Users/incidents may span splits; this is not automatically an unseen-user/attack-family test. Report overlaps and label coverage. Insufficient test labels must be reported, not repaired by moving boundaries or retuning.

**Fixed pilot:** targets [2010-01-09, 2010-03-09), wholly within global training; original warmup; every observed entity/action; 70/30 event-count split at whole groups; independent pilot-training preprocessing and namespace; original event identities. M4 later measured 225,251/96,521 pilot train/validation targets with zero incident matches. Use a predeclared fixed schedule for mechanics/resources; AP/AUROC are undefined and cannot guide pilot selection. Do not search labels for a better pilot. If a different preparation cannot fit the interval or makes empty partitions, stop and record a time/count-based revision before comparison.

<a id="5-how-training-works"></a>

## Step 4 — Teach compatibility with two contrast tasks

A **contrast** is an artificial altered input. Observed-task positives may contain incidents; altered-task negatives may be plausible. They are not verified benign/attack labels.

| Task | Preserved inputs | Altered input |
|---|---|---|
| Event loss | Valid event types; both histories remain available | Destination, action or permitted timestamp |
| Cross-relation loss | Event and same-relation context | Other-relation context |

For a device Connect, a cross contrast keeps device context fixed and replaces session context with a donor's eligible earlier activity. Keep relation contexts separately accessible before fusion; replacing one must not change the event, other inputs or persistent history. Match availability/approximate volume, preserve time order and remap identities consistently. Donors/entities must be available strictly earlier from training/warmup, never validation/test/later records or annotations. Rebuild changed endpoint/time features and history; altered time stays within training and no later than original time.

M2 found prior pair session activity for every device event and a latest Logon before all labeled device events. Merely detecting absent login is insufficient.

Let pθ(e given H) be the shared compatibility output in (0,1), θ learned parameters and H the pair of earlier relation contexts. The training penalties reward observed compatibility and penalize generated compatibility:

```math
\ell_{\mathrm{event}}(e)=
-\log p_\theta(e\mid H)
-\frac{1}{m}\sum_{j=1}^{m}\log\left[1-p_\theta(\widetilde{e}_j\mid H_j)\right].

```

```math
\ell_{\mathrm{cross}}(e)=
-\log p_\theta(e\mid H)
-\frac{1}{q}\sum_{j=1}^{q}\log\left[
1-p_\theta\left(e\mid\mathcal{H}_r^{\lt t},\widetilde{\mathcal{H}}_{\neq r,j}^{\lt t}\right)
\right].

```

Here m is the number of valid altered events ẽ_j, with rebuilt histories H_j. In the cross loss, q counts replacement histories; the tilde marks the replaced other context. Each log penalty grows when the model favors the wrong training-task input. For one observed p=0.8 and one generated p=0.2, either task's penalty is −log(0.8)−log(0.8) ≈ 0.446 (natural logarithms). This illustrates the loss, not detection performance.

Average each task over its eligible targets, then minimize:

```math
L=L_{\mathrm{event}}+\lambda L_{\mathrm{cross}}.

```

Lambda weights the extra task; the reference sets it to zero. The repeated observed-positive term is intentional and must be matched in auxiliary controls. An empty cross-eligible training unit contributes zero cross loss; record eligibility and failed sampling.

At evaluation, convert compatibility to anomaly score:

```math
s_e=1-p_\theta(e\mid H).

```

For p=0.2, s=0.8: higher means more anomalous under the contrast task, not higher calibrated attack probability. Native baseline scores retain their recorded direction conversions.

## Step 5 — Rebuild history for each selected model

A **checkpoint** saves learned parameters. A model's dynamic history is different: it depends on the observed prefix already replayed. Reset/replay warmup each training epoch; never carry later-epoch/validation state backward.

For each selection candidate: use a separate evaluation-mode instance with frozen parameters/preprocessing → reset history/counts/caches → replay warmup and all training without optimization → score validation causally → let the external evaluator join labels and return aggregate AP. Do not validate from history built while parameters changed. A cached prefix is allowed only if equivalent for that exact checkpoint, preprocessing and prefix.

For final testing, freeze settings, preprocessing, evaluator, seeds and selected checkpoint; reset/replay warmup + training + validation without fitting, then score test. Validation labels inform selection through aggregate metrics, never features/loss/state/sampling. This is self-supervised training with label-informed development, not wholly label-free selection. No training-plus-validation refit is included.

## Step 6 — Compare models with matched opportunities

| Comparison | Question |
|---|---|
| EdgeBank | Is pair memory enough? |
| Adapted MIDAS-R | Are endpoint bursts enough? |
| Isolation Forest | Are flat current/context and causal summary features enough? |
| Same-history reference, λ=0 | What does the same graph architecture learn without the extra task? |
| Proposed, λ>0 | Does explicit cross-relation training add value? |

Match graph architecture, capacity, inputs/history, targets and development opportunity. Match/disclose tabular windows; endpoint-only heuristics intentionally use less information. Record published-method adaptations, including MIDAS-R's causal update order.

Additional controls: **same-relation auxiliary** replaces same rather than other history, matching eligible targets, weight, positive/negative structure, contrast count, capacity, steps and tuning. Event loss retains all targets; broader-eligibility proposed runs are separate. **Shuffled training** disrupts other-history alignment consistently on every training path using causal matched donors, while keeping actual observed state and evaluating on genuine histories. **Inference disruption** uses a fixed seeded causal replacement at evaluation only; report separately. Log donor acceptance/difficulty: equal difficulty is not guaranteed.

A gain over controls supports this setting's hypothesis, not novelty or causation. Beating one forest is not superiority over all tabular models.

<a id="8-how-success-is-measured"></a>

## Step 7 — Measure ranking, review yield, uncertainty and cost

**Average Precision (AP)** is primary: lower a threshold over the complete observed-event split and average precision using the recall gained at each threshold. Precision is selected positives/selected events; recall is selected positives/all positives.

```math
AP=\sum_k(R_k-R_{k-1})P_k.

```

At threshold k, P_k is precision and R_k recall, starting at recall zero. Example: positive events at ranks 1 and 3, with distinct scores, give AP = ½×1 + ½×⅔ ≈ 0.833. AP depends on prevalence; report split counts/prevalence and pooled/per-relation AP and AUROC. AUROC measures positive-versus-background ordering, with half credit for ties. Neither describes only the top alerts. Do not average batch APs or seed scores into an undeclared ensemble. Equal scores stay tied for AP/AUROC. AP requires positives; AUROC needs both classes. Store undefined values as JSON null with reasons.

### Daily review budget

Use one shared **K=50 per source-calendar day**, retrospective end-of-day review rather than live alert release. Sort by descending score, then ascending event_idx. This deterministic set is primary for daily/incident metrics and applicable bootstrap comparisons. Each relation reports its part of that set, not another 50 slots.

Let n_d be events, k_d=min(50,n_d) selections, a_d selected matches and p_d all matches on day d:

```math
k_d=\min(50,n_d),\qquad
\mathrm{Precision@K}_d=\frac{a_d}{k_d},\qquad
\mathrm{Recall@K}_d=\frac{a_d}{p_d}.

```

```math
\mathrm{MicroPrecision@K}=\frac{\sum_d a_d}{\sum_d k_d},\qquad
\mathrm{MicroRecall@K}=\frac{\sum_d a_d}{\sum_d p_d}.

```

If a day selects 50 events, finds 5 matches and contains 20 matches, precision=5/50=0.10 and recall=5/20=0.25. Macro precision averages nonempty selected days; macro recall averages positive days with their count. Micro metrics pool numerators/denominators. No-positive nonempty days contribute zero precision and k_d unmatched selections; recall is undefined. Empty days have neither metric. Unmatched selections are apparent false alerts, not verified benign activity.

Chronological tie-breaking can favor earlier activity. Report expected uniform random-tie yield separately: p_> + (k_d−n_>)p_=/n_=, where above-cutoff and tied groups have event counts n and positive counts p. This expectation is not a selected event set and never replaces primary metrics.

**Incident coverage:** fraction of represented incident instances with at least one matched event selected. Count each once, preserve multiple memberships, report excluded incidents and split overlap; zero represented incidents means undefined coverage. It is distinct from event recall, scenario-template coverage and full campaign reconstruction.

**Fairness/stability:** predeclare equal validation-scored trial budgets, equal per-trial compute caps, search spaces and stopping rules. Select on pooled validation AP; count unsuccessful trials and actual costs. Report unused heuristic budget rather than redundant trials. Use three recorded stochastic/neural seeds; report each result, mean and sample SD, identifying deterministic methods.

**Uncertainty:** 2,000 paired moving-block replicates of consecutive source-calendar days; seven-day blocks primary, one/fourteen-day sensitivities, 95% percentile intervals. Sample blocks with replacement to the original duration and truncate the last. Use identical blocks across models/seeds, preserve repeated day occurrences, recompute pooled metrics, and average paired seed differences within each replicate. Keep no-positive blocks/undefined replicates without redraw; below 95% valid flag unreliable. Report duration/available blocks. This resamples saved predictions conditional on trained models, not training/memory replay. Incident coverage stays descriptive. Sparse positives, drift and long incidents limit interpretation.

The primary gain is AP_proposed − AP_reference. A positive interval supports improvement in this setting; practical useful gain relative to yield/cost still needs a recorded threshold.

Measure optimization/epoch, warmup/replay, validation and total tuning separately. Inference ms/1,000 events includes features/retrieval/transfers/scoring/updates, synchronized on accelerators; loading, metrics and writing are separate. Report hardware/software, precision/batches and peak RAM/GPU allocated/reserved memory in decimal MB. Throughput is not individual latency or deployment readiness.

## Step 8 — Save complete outputs and hand off the contract

Use Parquet observed rows and physically separate evaluator annotations, with types and exact APIs in [3.3](../protocol/03-3-Interface-Spec.md). Administrative raw_id/event_idx/split support ordering/joins only; graph endpoints support identity, not numeric predictors. The annotation table has event_idx, label, incident_ids and scenario_ids, retaining incident→scenario mapping.

Every adapter exposes fit, reset_state, update_state and score_and_update; reset preserves fitted values while clearing dynamic history. A selection hook allows frozen external evaluation. Save one prediction per target, with finite successful score or null/error/reason. Missing/failed runs are invalid, never silently filtered. Evaluation JSON retains versions, actual manifest/checkpoint/configuration, validity, counts, metrics, availability/eligibility and resources. Comparison/diagnostic artifacts are separate.

Keep sources, prepared tables, mappings, memberships and data-bearing outputs local under M2's use scope; retain notices and revisit terms before changed use/distribution. No hosted processing is included.

**What remains outside M3:** M5 chooses encoder/dimensions, scopes/retention/samplers and training settings within this contract; baseline settings and fair search budgets require recorded decisions. Taxonomy probes/exclusion arguments, practical useful-gain threshold and required instructor approval remain separately tracked. Implementation must reject incomplete/future/overlapping prefixes and preserve whole groups. [M4](04-Pipeline-and-Baselines.md) later records its completed verification; M3 approval alone certifies none of it. M6 freezes choices and evaluates held-out events.

**Readability revision:** explanations/examples and organization changed; protocol version, decisions and acceptance did not. Examples are illustrations, not new results or proofs.

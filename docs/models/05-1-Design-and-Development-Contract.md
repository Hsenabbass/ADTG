# 5.1 — Model design and development contract

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Design deliverable complete — ready for project-owner review; implementation and experiments not started.

**Updated:** 7 November 2026

**Contributors:** Codex (prior-work review and design). Human implementation/review assignments remain open.

**Review:** Documentation consistency and mathematical design checked by the author. Independent review and project-owner acceptance are not recorded; no implementation is being certified.

**GitHub:** [#31](https://github.com/Hsenabbass/ADTG/issues/31) — remains open pending independent review and acceptance of the delivered design.

**Depends on:** Accepted M1–M4 findings.

## Goal

Choose one small implementable temporal-graph design and a bounded development contract. Make its difference from closest prior work concrete without reopening the approved M3 task, losses or evaluation.

## Prior-work review

The design review read the instructions, all M1–M4 main reports, relevant research/data/baseline issue records, all three protocol details, M5–M8 plans, loader/features, detector and runner/experiment interfaces, supporting tests and aggregate verification. It did not rerun tests, train models, download new papers or load real held-out records.

| Evidence | Consequence for M5 |
|---|---|
| [M1 report](../milestones/01-Research-Foundations.md), [paper/source review](../research/01-1-Paper-Review.md), [hypothesis](../research/01-2-Main-Hypothesis.md) | Typed aggregation already exists. Check the concrete objective/context construction against Reha/THGNN, KAIROS, ReadGraph/ExpGraph and relevant history contrasts. CTDG code offers candidates, not a winner. FusionITD/LAN remain focused follow-up leads, not mandatory implementations. |
| [M2 report](../milestones/02-Data-Feasibility.md), [contents](../data/02-1-Contents-and-Graph-Mapping.md), [selection](../data/02-2-Access-and-Selection.md) | Keep session/device user–computer events, local use and weak/synthetic-label limits. Every device event has prior session history; only 447 users have device events. Learn more than missing login and handle expected absent device context. |
| [M3 report](../milestones/03-Study-Design.md), [task](../protocol/03-1-Task-and-Splits.md), [training/comparisons](../protocol/03-2-Evaluation-and-Comparisons.md), [interface](../protocol/03-3-Interface-Spec.md) | Preserve settled chronology, inputs, losses, score, splits, controls, metrics and all 16 taxonomy combinations. Encoder/history, sampling and training details remain M5 choices. |
| [M4 report](../milestones/04-Pipeline-and-Baselines.md), [4.1](../data/04-1-Canonical-Data-Pipeline.md), [4.2](../baselines/04-2-Baselines-and-Detector-Contract.md), [4.3](../baselines/04-3-Evaluation-and-Provenance.md), [4.4](../baselines/04-4-Integration-and-Runs.md) | Reuse prepared data/manifests, raw summaries/masks, preprocessing definitions, lifecycle, evaluator and artifacts. Low fixed-setting baseline yields do not establish neural benefit or replace fair tuning. |
| [Recorded verification](../../verification/issue44_verification.json), [setup](../../START_HERE.md) | Earlier evidence records 116 tests, 11 workers and checkpoint/fresh-process checks. Preserve those artifacts; new classical runs are not a starting prerequisite. |
| Current loader/features, base adapter, runner and experiment source | Development loading separates labels/test. Classical fit timing wraps one epoch with float64 metadata; neural checkpoint-hook wiring and actual model/sampler eligibility are not supplied. Extend these intentionally in M5. |

**Gap conclusion:** no evidenced previous implementation defect requires M1–M4 to reopen. The earlier planning pass corrected two stale documentation statements: 4.1's final M4-active wording and 4.3's UTC wording. M1/M2 final review records and M3's instructor-approval/usefulness items remain visible, without changing approved findings or claiming approval.

## 1. Decision in plain language

Build a small **relation-separated temporal neighborhood encoder**, written locally using PyTorch primitives. For each event, it looks at recent activity involving its user, its computer and their pair, separately for session and device activity. It combines those six summaries with the event's attributes and existing causal count/elapsed features, then produces one compatibility score.

An embedding is a learned vector for a category; attention forms a weighted summary of earlier records. There is **no recurrent learned node memory**. Historical records are encoded again with the current weights. This keeps history replacement exact, avoids training gradients through an entire log and simplifies checkpoint replay. It is an initial, deliberately limited graph model: one-hop neighborhoods, not multi-hop paths or a reproduction of TGN, GraphMixer or another named encoder.

The reference and proposed models have exactly the same inputs and parameters. The proposed model additionally learns to distinguish real event/other-relation-history pairings from matched artificial replacements. This objective, its controls and measured value are the research question; the encoder itself is not claimed as novel.

The following choices are the **initial M5 contract**, not M6's final frozen settings. Change them prospectively with a reason and ledger entry before new trials; repeat affected checks. Poor validation results alone do not authorize an unrecorded search.

## 2. Objects, information and history

An event is $`e=(u,v,t,r,a,c)`$: user, computer, source-calendar timestamp, relation, valid action and fixed initial role/department context. Let $`\mathcal R`$ be a finite set of relations; the implemented experiment fixes $`\mathcal R=\{\mathrm{session},\mathrm{device}\}`$. State $`D_t`$ contains **observed events strictly before** $`t`$, never generated events or incident labels. Parameters $`\theta`$, fitted preprocessing $`\eta`$ and random streams are distinct from this dynamic state.

Assumptions: timestamps and permitted attributes are available when replayed; records are validated and canonically ordered; whole equal-time groups are supplied. Source timezone is unknown. Preprocessing and weights may use the permitted training partition: causal scoring claims below hold **conditional on fixed fitted parameters/preprocessing**, not on perturbing training data and refitting them.

### History policy: recent records plus explicitly older summaries

Use a 24-hour raw-event window and retain the latest **K = 32 records per channel**. The three disjoint channels for each relation are:

- **Pair:** source is $`u`$ and destination is $`v`$.
- **User remainder:** source is $`u`$, destination differs from $`v`$.
- **Computer remainder:** destination is $`v`$, source differs from $`u`$.

Within one relation these do not double-count an event. Membership uses typed endpoint identities, never their numerical magnitudes. Select the latest records in canonical order and present them chronologically. Raw records satisfy:

```math
 t-86400\ \le t'\lt t,\qquad
 B_{\rho,j}(e)=\mathrm{latest}_{32}
 \{e'\in D_t:r'=\rho,\ e'\text{ belongs to channel }j\}.
```

The set inside `latest` is additionally restricted to the displayed time interval. Ties at the cutoff use M3's canonical ordering; no member of the current timestamp group is eligible. No random neighbor sampling is used initially. A day-long window aligns with the existing 24h summaries and bounds raw-state cost; K = 32 keeps multiple events per scope at small attention cost. Neither limit is claimed optimal. Longer raw dependencies are intentionally omitted, apart from the declared last-seen summaries.

**The complete information horizon is not just 24 hours.** Keep the latest-ever timestamp and an ever-observed mask for each inclusive user/computer/pair × relation scope. These supply M3's six uncapped elapsed times. Counts use every eligible record in the inclusive scope over 1h/24h, not just 32 sampled tokens. Thus the policy is: **24h detailed neighborhoods + 1h/24h counts + all-prefix last-seen timestamps**. Do not silently feed another all-history cache into the model.

A cold node has no records, zero counts, missing elapsed and false masks. An old but currently inactive node can have an ever-observed mask and elapsed value while its retained channels are empty. Each channel has a separate retained-record mask. Return zero for an empty attention vector and retain the masks; use the common scoring head for every event, with no fixed missing-history penalty.

### Inputs and dimensions

| Input | Exact initial representation | Size |
|---|---|---:|
| Current action / relation | Learned categorical embeddings, shared across all variants | 8 / 4 |
| Current role / department | Train-vocabulary embeddings with separate missing and unknown entries; no later LDAP | 8 / 8 |
| Current calendar | M4's hour sine/cosine, weekday sine/cosine, weekend flag | 5 |
| Current vector | Concatenate the above, affine map and tanh | 33 → 32 |
| Historical token | Action (8), relation (4), calendar (5), age (1), endpoint-match bits (2), counterpart recurrence (1) | 21 → 32 |
| Relation context | Three attended vectors (3 × 32), six counts, three elapsed, three ever masks, three retained masks | 111 |
| Shared head input | Current vector + two relation contexts in fixed session/device order | 254 |
| Head | Affine 254 → 64, ReLU, affine 64 → 1, sigmoid | One scalar |

Historical age is $`\log(1+(t-t')/\mathrm{second})/\log(86401)`$. Endpoint bits indicate $`u'=u`$ and $`v'=v`$. Counterpart recurrence is $`\log(1+n)/\log(1+N)`$: in the full 24h channel, $`n`$ counts records with that token's opposite endpoint and $`N`$ is channel size (for pair records, use the pair, so recurrence is one). These counts are computed before truncation. This preserves a small amount of neighborhood repetition without learned identity embeddings. Tokens have no role/department inputs; those describe the current user only.

The 18 continuous summaries (six elapsed and twelve counts) use `log1p`, zero imputation of absent elapsed and training-only population standardization, as defined in `src/data/features.py`. Fit separate full/pilot preprocessing; keep availability masks unscaled. Reuse M4 category vocabulary identities with explicit missing/unknown embedding entries. Newly added age/recurrence features have the fixed formulas above and no fitted scale. Historical calendar uses the same source-calendar formula as current calendar. Do not feed already transformed columns through another transform.

For $`R_c,D_c`$ role/department vocabulary sizes **including** missing/unknown, the specified network has $`20521+8(R_c+D_c)`$ parameters, below **30,000** for this data. Exceeding that cap means the implementation differs from this design and requires reconciliation. No dropout, normalization layer, pretrained weights, learned node ID vectors or auxiliary scoring head is included initially.

### Feature/history matching and intervention paths

| Information | All four learned variants at ordinary evaluation | Existing Isolation Forest / M6 responsibility |
|---|---|---|
| Action, relation, five calendar features, initial role/department | Same current fields and learned embeddings | Same raw fields; M4 uses train-fitted categorical encodings/unknown flags rather than embeddings |
| Six elapsed values and ever-observed masks | All-prefix last-seen times; all six masks | Same historical reach and definitions; keep this parity when tuning |
| Twelve 1h/24h counts | Inclusive user/computer/pair scopes, every eligible record | Same windows, scopes and boundaries already provided by M4 |
| Ordered raw tokens and counterpart recurrence | Six channels × at most 32 recent records | No raw-token encoder in IF; disclose this representation difference |
| Six retained-channel masks | Distinguish a sampled empty channel from older observed activity | Extra neural retention indicators, not IF's ever-observed masks |
| Training perturbations | Proposed/control interventions differ exactly as specified below; genuine evaluation inputs match | IF gets no contrast loss; fair tuning remains M6 work |

No IF rerun or M4 feature change is required to start M5. Matching historical reach does not make the graph and tabular representations identical. If a later window changes, reconcile counts, elapsed reach, token retention and baseline disclosure together before dependent comparisons. For destination corruption, rebuild both slots, their inclusive summaries and retained masks, token membership/recurrence and attention outputs. For one-slot replacement, replace every item owned by that relation only; fitted scalers and current attributes stay fixed. No original-slot summary can bypass replacement through the current vector or another cache.

### Attention and scoring equations

Let $`q=\tanh(W_x x_e+b_x)\in\mathbb R^{32}`$. For token input $`y_i\in\mathbb R^{21}`$, define $`h_i=\tanh(W_y y_i+b_y)`$, $`k_i=W_kh_i+b_k`$ and $`v_i=W_vh_i+b_v`$. All affine maps are shared across channels/relations; each channel has a learned query offset $`g_{\rho,j}\in\mathbb R^{32}`$.

```math
\begin{aligned}
 \alpha_i&=\frac{\exp((q+g_{\rho,j})^T k_i/\sqrt{32})}
 {\sum_{l\in B_{\rho,j}(e)}\exp((q+g_{\rho,j})^T k_l/\sqrt{32})},\\
 z_{\rho,j}&=\sum_{i\in B_{\rho,j}(e)}\alpha_i v_i.
\end{aligned}
```

Use a stable softmax; do not evaluate it on an empty set. Append that relation's own summaries/masks to its three vectors, obtaining $`z_\rho\in\mathbb R^{111}`$. No branch reads another relation's summaries. With concatenation denoted by brackets:

```math
\begin{aligned}
 b_e&=w_2^T\mathrm{ReLU}
 (W_1[q,z_{\mathrm{session}},z_{\mathrm{device}}]+b_1)+b_2,\\
 p_\theta(e\mid D_t)&=\sigma(b_e),\\
 s_e&=1-p_\theta(e\mid D_t).
\end{aligned}
```

$`W_1\in\mathbb R^{64\times254}`$, $`w_2\in\mathbb R^{64}`$. Compute scores in float32 and export them as float64 without claiming extra precision. The reference already sees both contexts. Mathematical sigmoid values lie in (0,1); finite precision can round to 0/1, so score validation permits [0,1]. Training operates on logits with stable binary cross entropy, never `log` of rounded sigmoid outputs.

For more than two relations, the definition supplies one 111-dimensional slot per relation and a head input of $`32+111|\mathcal R|`$. A future extension must choose which other relation(s) to replace and recheck eligibility/budgets; a two-relation proof or result does not establish that extension's detection quality.

## 3. Contrasts and matched variants

### Event contrasts

Use **one** event contrast per observed training target. Keep user, relation, action, time and initial attributes fixed and sample a different computer uniformly from computers observed strictly before $`t`$. There is no rejection loop: enumerate eligible computer IDs in a stable order and draw one excluding the original. Rebuild **both relation contexts and all endpoint-dependent summaries** for the changed pair.

If no alternative computer exists, flip the action within the same relation (Logon ↔ Logoff, Connect ↔ Disconnect). This is always a different valid action for the initial schema and provides a defined event loss even on a first-event fixture. Rebuild action-dependent current features/query. This fallback is logged; it is not evidence of a real anomaly. No timestamp corruption or future-positive exclusion is used initially. Generated negatives can be plausible, including events that occur later; later activity must not be inspected to reject them.

### History donor distribution and replacement

For a target relation slot $`\rho`$, consider distinct anchor pairs already observed in warmup/training strictly before the target. A donor anchor must have a different user **and** computer from the target. Build its history **at the target's actual time**, with the same policy; no time translation is used. Propose a uniform ordered sample of at most **16** anchors without replacement from that causal pool. Fingerprint the remapped ordered records (integer nanosecond times, relation/action, canonical local endpoint identities) plus raw inclusive counts, last-seen times and masks with SHA256 over compact canonical JSON. Exclude learned weights or transformed floating values. This is a bounded proposal/rejection sampler, not a promise to find every possible donor.

Accept a candidate only if it has:

1. Exactly the same three inclusive ever-observed masks and three retained-channel masks as the genuine slot.
2. The same three inclusive 24h count bins $`\lfloor\log_2(1+c)\rfloor`$ (approximately, not exactly, matched volume).
3. A nonempty retained slot, a different remapped record/summary fingerprint, and valid typed, earlier records.

Map the donor's central user/computer to the target's central user/computer. Map every other user/computer injectively to distinct anonymous typed local identities, preserving repeated identities and excluding the central identities. Only equality/incidence and recurrence are exposed to the encoder; original donor ID values never are. Recompute endpoint bits, recurrence and all slot features under this mapping. Calendar/age are unchanged because donor records keep their original earlier timestamps. The all-prefix elapsed values/masks come from the donor's corresponding scopes, not the target's original cache.

The replacement is the **entire slot**: tokens, counts, elapsed values, ever/retained masks and any derived/cache representations. Current attributes and every input of the non-replaced relation remain byte-for-byte unchanged before numerical encoding. A donor is an artificial local context, not a claim that these events actually occurred for the target entity. Matching controls availability and coarse volume, not contrast difficulty, all marginal statistics or causal confounding.

Take the first accepted donors in proposal order. Record pool/proposal/accepted counts and each rejection reason. If insufficient valid donors exist in those 16 attempts, report failure and skip the affected auxiliary term, never broaden criteria silently. At inference-only disruption the same rule may use earlier replayed validation observations; training samplers use warmup/training only.

### Common eligibility and shuffle details

Prepare a model-independent donor plan using keyed random streams and raw observed state. A direct auxiliary target is eligible only when **both relation slots have retained records**, the sampler finds **two distinct other-relation donors** and **one same-relation donor**. The two other donors must also have distinct remapped fingerprints. This common population is deliberately narrower than the maximum possible cross-loss population; report the exclusion rate by relation. It changes auxiliary training only: event loss and ordinary scoring retain every target.

| Variant | Event loss inputs | Auxiliary positive / negative; initial weight |
|---|---|---|
| Reference | Genuine contexts | None; λ = 0 |
| Proposed | Genuine contexts | Genuine pairing / first other donor; λ = 0.5 |
| Same-relation auxiliary | Genuine contexts | Genuine pairing / same-relation donor; λ = 0.5 |
| Shuffled training | Replace other slot wherever it enters training | First other donor / second other donor; λ = 0.5 |

For shuffled training, disruption also applies to each corrupted event's other-history path, rebuilding its own donor plan for its changed endpoints. Genuine same-relation histories remain unchanged. Outside common auxiliary eligibility, still shuffle the event-loss other slot whenever at least one valid donor is found; if none exists, keep it genuine and log that exception. Thus this control has a measured disruption rate, not an invented guarantee that every target is shuffled. All ordinary evaluation uses original histories. Inference disruption is a separately saved diagnostic of the proposed checkpoint, with no retraining or state modification.

Pair initialization and event-corruption streams across variants for a given seed. Keep separate keyed streams for same donors, other donors and diagnostic disruption; key them by seed, namespace, epoch, event identity, hypothetical endpoint/action fields and purpose. Serialize this tuple as compact UTF-8 JSON, SHA256-hash it, interpret its first 16 digest bytes as an unsigned big-endian integer, and initialize a NumPy `Generator(PCG64)` for that purpose. Implement this exact convention in 5.2; never use Python's process-randomized `hash`. A variant cannot change another variant's eligibility by consuming more random draws. Auxiliary contrast count is one for all three trained auxiliary variants; their positive term, λ, target population and optimizer cadence match. Two sampled other donors support shuffling; only one auxiliary negative contributes per target. Optional broader-eligibility runs are excluded from this initial budget.

### Loss and its meaning

For logit $`b`$ and synthetic contrast-task target $`y\in\{0,1\}`$:

```math
 \mathrm{BCE}(b,y)=\mathrm{softplus}(b)-yb,
 \qquad \frac{\partial\mathrm{BCE}}{\partial b}=\sigma(b)-y.
```

For a timestamp group $`G`$ and common auxiliary subset $`A_G`$, define the actual training unit:

```math
\begin{aligned}
 L_G={}&\frac1{|G|}\sum_{e\in G}
 [\mathrm{BCE}(b_e,1)+\mathrm{BCE}(b_{\widetilde e},0)]\\
 &+\lambda\frac1{|A_G|}\sum_{e\in A_G}
 [\mathrm{BCE}(b_e^{+},1)+\mathrm{BCE}(b_e^{-},0)].
\end{aligned}
```

The auxiliary expression is defined as zero for $`|A_G|=0`$. Reference λ = 0 omits it. Superscripts +/− denote the variant's tabled auxiliary inputs, not CERT labels. This is M3's loss with $`m=q=1`$ and eligible-target averaging; the repeated observed term is intentional. One optimizer step per timestamp group weights training units by group, rather than asserting exact equivalence to one full-dataset averaged gradient. This cadence is shared across variants and recorded in costs.

**Derived interpretation:** for fixed positive and generated-negative distributions with densities $`f_+,f_-`$ under equal class weighting, pointwise expected binary cross entropy is minimized at $`p^*(x)=f_+(x)/(f_+(x)+f_-(x))`$ wherever the denominator is positive. Differentiate $`-f_+\log p-f_-\log(1-p)`$, set its derivative to zero and use its positive second derivative. The actual auxiliary mixture/repeated positives changes these effective densities/weights. This explains compatibility with the chosen generation task; it proves neither attack calibration, optimizer convergence nor improved AP.

## 4. Training, state and checkpoint procedures

Initial settings: **AdamW**, learning rate **0.001**, weight decay **0.0001**, betas **(0.9, 0.999)**, epsilon **1e-8**, gradient global-norm clip **1.0**, **two complete epochs** for every fit. Use PyTorch's seeded default affine/embedding initialization; identical full state dictionaries start paired variants. No learning-rate schedule or data shuffle. One optimizer step after each whole timestamp group. Work in microbatches of at most **64 target events** for large groups, keeping the same weights/state, accumulating losses normalized by the group's precomputed target/eligibility counts; no optimizer step or observed update between pieces.

No learned hidden state crosses groups, so there is no backpropagation through time or detached recurrent memory. Historical tokens are constants as records, but their current encoder computations receive gradients. Do not cache learned embeddings across optimizer steps/checkpoints; raw deterministic retrieval caches must carry their state/config identity.

```text
RETRIEVE(e, D, config):
  require validated observed state with timestamps strictly before e.time
  read 24h relation/channel records and all-prefix last-seen summaries
  compute inclusive counts, truncation, masks and token features
  return current attributes and separately owned relation slots

TRAIN(epoch, theta):
  reset observed state; replay warmup without losses/optimization
  for each complete training timestamp group G in canonical order:
    keep theta and D unchanged while forming every target/contrast input
    create keyed event contrasts, donors and common eligibility
    compute group-normalized losses/gradients, in microbatches if needed
    commit only G's genuine observed events in canonical order
    take one clipped optimizer step; clear gradient buffers
  save candidate with weights, preprocessing/config identities and provenance

EVALUATE(candidate, partition):
  create separate instance; freeze theta and preprocessing; evaluation mode
  reset state; replay full warmup + training with no optimization
  score every validation timestamp group before committing its genuine events
  send complete predictions to existing external evaluator
  return aggregate metrics and costs; do not modify training instance

REPLACE(slot_rho, donor):
  construct fresh slot from remapped donor records and donor summaries
  preserve current event, all other slots and persistent state
  return hypothetical scoring input only
```

These are specifications, not implemented procedures. At each full-fit epoch, use frozen reset/replay evaluation above: **two** validation candidates per variant, select highest pooled AP (earlier epoch wins an exact tie). Pilot checkpoints use the fixed second epoch only; score its complete pilot validation without AP selection. No extra best-of-many seeds/configurations. A nonfinite/incomplete run fails and cannot supply a result. Training resume is initially unsupported: restart cleanly and charge the repeat.

Checkpoint must include weights, preprocessing and vocabularies, configuration, epoch, seed/RNG identities, code revision plus uncommitted patch hash if applicable, source/data/manifest identities, library/device/precision/thread settings and parameter count. Dynamic state is reconstructed by replay. Future training resume requires a separate specification for optimizer and RNG restoration. Fresh-process score agreement target is `atol=1e-6, rtol=1e-5` on the same stack, with event identity/count equality; also check ranking/tie and metric differences explicitly because close scores can change AP. Do not promise bitwise or cross-machine equality from seeds alone.

## 5. Conditional correctness arguments and review obligations

These are design arguments checked by the author, conditional on the specified procedures. They certify no unimplemented code. The component owner supplies implementation links and independent fixture evidence in 5.2–5.5; a different reviewer records the later audit.

| Claim | Assumptions and statement | Argument now | Required implementation evidence / limit |
|---|---|---|---|
| **D1 — Causal read/update** | Fixed θ/η; validated sorted groups; every historical input has time strictly before target. | Induction: reset state is empty; warmup commits earlier groups. A group reads unchanged prior state; retrieval filters strictly earlier records; only after all reads are genuine group events committed. Hence the next group has exactly its observed prefix, subject to declared retention/summaries. Donors use that same prefix. | 5.2 oracle/future-perturbation/group tests, then 5.3 integration. Refitting θ/η after changing training data is outside this claim. |
| **D2 — Replacement isolation** | Slot construction reads only that relation plus fixed current attributes; no mixed cache. Replacing ρ preserves every other slot and observed state. | The score's dependency graph factors into q and separate z slots. Fresh replacement touches only zρ; no write to D occurs. Shared weights do not mix forward inputs before fusion. | 5.2/5.4 compare complete input trees and state snapshots. Both-relation endpoint corruption is intentionally different. |
| **D3 — Finite sampling and scoring** | Finite validated prefix; four valid actions; finite model values. Each target has one event contrast; donor search terminates; empty histories score. | Destination draw excludes original, or the valid action flip differs. Donor loop examines at most 16 candidates. Empty attention is zero rather than division by zero; head still exists. | 5.2 shortage/first-event fixtures; 5.3 nonfinite handling. Finite inputs alone do not prove numerically finite weights after optimization. |
| **D4 — Reference reduction / matching** | Same initialization, event inputs/streams, step order and deterministic arithmetic. Proposed with λ = 0 reduces to reference. | Removing the auxiliary summand leaves identical forward event losses/gradients and updates, inductively. Extra donor draws cannot consume event/init randomness. | 5.4 λ-zero numerical parity and parameter/step/eligibility audit. With λ > 0, gradients and weights are expected to differ. |
| **D5 — Frozen replay** | Same raw prefix/config/η/θ; deterministic retrieval and fixed numerical stack. Reset/replay reconstructs scoring state. | Induction on observed groups; state stores raw records/summaries only, so it is independent of historical training weights. No evaluation optimizer or preprocessing mutation occurs. | 5.3 checkpoint/fresh-process tests plus mode/state checks. Numerical tolerances and platform differences remain separate. |
| **D6 — Typed ID renaming** | Consistent bijection of IDs within user/computer namespaces, identical record order and fixed metadata. Genuine-input scores are invariant, with inputs held fixed rather than resampling contrasts after renaming. | Equality, channel membership, recurrence and counts are preserved; numeric ID values/embeddings never enter the head. Therefore token features and scores are unchanged. | 5.5 renaming fixture. This does not remove role, activity or population shortcuts. |
| **D7 — Resource scope** | Indexed queues/counts; K bounded; fixed width d = 32. Per-target attention work is O(3\|R\|Kd²); raw storage O(N24h + number of observed scoped keys), excluding loaded tables. | At most 3\|R\|K tokens are encoded; last-seen maps persist while raw queues expire. Retrieval/recurrence still must scan/index the full eligible window; no O(K) total retrieval claim is made. | 5.2 index cost and 5.6 actual runtime/peak RAM. No measured throughput or feasibility guarantee yet. |

BCE identities follow from differentiating softplus; D1–D6 are conditional algorithm arguments, not general detection theorems. Statistical confidence/coverage remains M3's approximate dependent-data procedure. Missing implementation evidence is expected downstream work, not a completed test. If a core claim fails, repair or narrow the design before dependent readiness runs.

## 6. Taxonomy contract and initial operational references

S/T/C/R are reference-relative predicates, **not** supervised CERT classes or four outputs of the network. For an explicit initial probe convention, use the following diagnostics; freeze their fitted references from training observations only, separately for full/pilot. They do not enter the loss, the primary score or checkpoint selection.

- **S (structure):** the directed pair has no same-relation event in the earlier 24h. This is a local recurrence criterion, not a universal definition of structural abnormality.
- **T (time):** unusually high surprisal of the event's weekday/hour bin given user and relation.
- **C (context):** unusually high surprisal of its action given relation, initial role and department. This intentionally excludes endpoint identity; it is distinct from S.
- **R (cross relation):** unusually high surprisal of the current action given relation and the other relation's latest earlier **pair** action and elapsed bin. Elapsed bins are (0,1h], (1h,8h], (8h,24h], and older than 24h. No earlier other-pair event makes R **unknown**, not anomalous or false.

For T/C/R use additive-one empirical categorical probabilities:

```math
 \widehat P(k\mid g)=\frac{n_{g,k}+1}{n_g+B},
 \qquad U(e)=-\log\widehat P(k_e\mid g_e),
 \qquad F(e)=\mathbb I\{U(e)>\tau\}.
```

$`B`$ is 168 calendar bins for T and 2 valid actions per relation for C/R. T groups are (user, relation); C groups are (relation, role, department); R groups are (relation, prior other-pair action, elapsed bin). $`n`$ counts eligible training targets; fit R counts using causal pair histories. For an unseen group, back off to relation-specific training frequencies with the same additive-one formula. If that relation has no training support, flag unknown instead of inventing a reference. Use the relation-specific empirical 99th percentile of training surprisals for each predicate, with the smallest observed value having cumulative proportion at least 0.99; use strict `>` and record ties. R calibration excludes unknown R. If a predicate/relation has no finite training calibration observations, its threshold and flag remain unknown. These are diagnostic thresholds fitted to training, not calibrated tail probabilities or a 1% false-alert guarantee.

This convention operationalizes probes; CERT labels remain separate. It captures only a small part of potentially learned structure/context/dependence. For example, the R diagnostic looks at one pair event while the encoder can use many neighboring events. A probe can change multiple flags, and the fitted T/C definitions are descriptive training references rather than a proof of online availability during training. Evaluate future-record perturbation claims with these fitted references fixed.

All $`2^4=16`$ binary patterns remain in the conceptual framework; unknown flags sit outside that complete-information binary table. Counting patterns proves only the size of a Cartesian product. It proves neither independence nor realizability/occurrence on CERT. S does **not** imply C by these definitions: an unseen user–computer pair can carry a frequent role/action combination, so S = 1 and C = 0. The C distribution contains no pair identity that would force an implication. This is a definitional counterexample, not an assertion that a particular incident has those flags.

5.5 starts here: D1–D7 and these criteria are its initial review inputs. It must retain a 16-row status table, construct representative fixtures with preservation checks, identify coupled/unknown cases and audit shortcut routes. Do not require 16 supposedly pure empirical classes or infer a missing-login attack rule from M2. Broader reference models and probabilistic guarantees remain future research, requiring new assumptions and evidence.

## 7. Runtime, reuse and numerical development budget

### Observed machine and pinned starting stack

Read on 7 November 2026, without loading held-out records: **Apple M3 Pro, 11 logical CPUs, 18 GiB unified RAM; macOS 26.6.2; CPython 3.14.5**. Free data-volume space was approximately **61.8 GiB**. These are machine readings, not model resource measurements.

Use a **separate `.venv-m5`**, CPU, float32, one active experiment worker, four intra-op threads and one inter-op thread. No MPS/CUDA, mixed precision or compilation initially. Seed Python, NumPy and PyTorch; enable deterministic algorithms and fail unsupported operations. PyTorch documents [the limits of reproducibility](https://docs.pytorch.org/docs/2.9/notes/randomness.html); seeds do not guarantee equality across releases/platforms.

Select **torch 2.9.1** as an explicit known release, not a claim of latest version. Official [PyPI release metadata](https://pypi.org/pypi/torch/2.9.1/json) was checked: CPython 3.14 / macOS ARM64 wheel `torch-2.9.1-cp314-cp314-macosx_11_0_arm64.whl`, SHA256 `1edee27a7c9897f4e0b7c14cfc2f3008c571921134522d5b9b5ec4ebbc69041a`. Use the ordinary CPython wheel, not the free-threaded `cp314t` build. Its [v2.9.1 license](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.1/LICENSE) permits redistribution with stated notices and includes third-party terms; preserve notices. This review copies no external model repository code.

Start the data/evaluation layer with the versions already recorded in M4's clean verification environment: NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, SciPy 1.18.1, scikit-learn 1.9.1, psutil 7.2.2 and pytest 9.2.0. Freeze all transitive dependencies and wheel hashes when 5.3 builds the isolated environment. **Wheel availability is verified; installation/import/autograd compatibility of this combined stack is not.** Before model trials, 5.3 must perform that smoke check and record the actual lock. If it fails, revise the runtime here before running; do not modify M4's working environment. No package was installed for 5.1.

Reuse local source at base revision `dc7e5d98fd62726d31a958f1375186a4f7d45c36`: data loaders/features/schema, base detector guards, evaluator/metrics, artifacts and provenance. M5 adds a neural adapter/controller rather than silently using the classical wrapper's one-epoch/float64 metadata. No external TGN/THGNN/ExpGraph implementation is vendored, so their unverified licenses/dependencies do not block this design.

### Caps declared before the first trial

| Item | Initial cap / rule |
|---|---|
| Architecture candidates | **One** design, hidden width 32, <30,000 parameters |
| History candidates | Default K = 32; at most **one K = 16 mechanics-only fallback**, used consistently across variants after a resource-triggered amendment; no window/architecture search |
| Optimization / contrasts | Two epochs; one step per timestamp group; one event contrast and one auxiliary contrast; λ = 0 or 0.5; no M5 hyperparameter sweep |
| Required pilot fits | Four variants × seeds 42, 43, 44 = **12 fits**, ≤1 elapsed hour each including replay/evaluation; epoch 2 fixed, no AP selection |
| Required full fits | Four variants × seed 42 = **4 fits**, ≤8 elapsed hours each including both checkpoint evaluations and replay |
| Full-validation selection exposure | **8 candidate evaluations total**, epochs 1/2 for each of four full fits; failures after evaluation still count. Diagnostic/reload rescoring of the same checkpoint is logged separately and cannot select new settings |
| Extra mechanics fits | At most **2 pilot seed-42 fits**, one reference and one proposed, only if the K = 16 resource fallback is invoked; ≤1h each, charged to diagnostic reserve |
| Replay/diagnostic reserve | **8 elapsed compute-hours**, including the two possible fallback fits, fresh-process full-validation repeat and inference/probe diagnostics |
| Failure/repair reserve | **12 elapsed compute-hours**, at most **2 clean fit restarts**; no additional validation candidate identities beyond the eight above without a prospective budget amendment |
| Total M5 compute | **64 sequential elapsed compute-hours**: 12 pilot + 32 full + 8 diagnostic + 12 repair; all failed/abandoned runs count. Human reading/coding/review time is separate, with no invented calendar deadline |
| Memory | **8 GiB peak process-tree RSS**, including controller/evaluator; no GPU allocation. Microbatch target cap 64 must preserve complete-group semantics |
| Storage | **6 GiB incremental** M5 environments/artifacts/caches; preserve existing data/M4 runs. Stop before free disk falls below **12 GiB** |

The mandatory 16 fits are not reduced if a cap is hit. First use artificial fixtures and the initial reference pilot to measure I/O, optimization, replay and evaluation throughput/peak memory. Project the complete four-variant matrix **before** full fits. A cap violation stops the run, preserves failure/cost evidence and returns to design review; it does not authorize partial validation or silently dropping controls/seeds. The K fallback is for measured resource failure, not better AP, and invalidated earlier runs remain in the ledger. Unspent reserved time is not additional search permission. These are ceilings to test, **not measured feasibility or promised completion times**.

### Cumulative ledger and M6 handoff

Maintain append-only local JSONL from the first fixture/trial, with an aggregate non-data-bearing review export. Each record includes: trial ID/parent and purpose; base code revision + patch hash; source/data/split-manifest hashes; full/pilot namespace; fitted preprocessing/vocabulary and configuration hashes; variant/seed/epoch and RNG stream identities; parameter/input/contrast/eligible-target counts; start/end/status and failure/retry reason; measured training/replay/evaluation/I/O/total seconds; peak process-tree RSS/device/precision/thread count; artifact/checkpoint/prediction hashes; **each** evaluator call and metric/undefined reason; selection/repair/exclusion decision and remaining budget. Never overwrite a failed attempt with its retry. Restricted records/predictions remain local.

M6.1 gets the initial fixed configuration and actual cumulative exposure, including M4's single settings and M5's eight allowed candidate evaluations. Candidate later search dimensions are learning rate, λ, K and possibly width, after measuring affordability; this does not start or pre-approve a sweep. M6 fairly tunes all three classical baselines as well as learned comparisons. Its final full-seed results and uncertainty remain later work; M8 still owns reproduction on another machine.

M3's **minimum useful AP/daily-yield gain relative to cost** stays an explicit project-owner decision before M6's evaluation commitments; there is no defensible measured cost yet from which to invent it. Instructor constraint approval stays open where required before dependent work. Neither blocks this mathematical design nor is treated as approved.

## 8. Closest-work comparison and choices left for later

| Earlier mechanism, from the [M1 source review](../research/01-1-Paper-Review.md) | Concrete distinction / limit of this design |
|---|---|
| Temporal encoders and learning-based link anomaly detection | Reuse the idea of prior-neighborhood encoding and observed/altered contrasts. This is a local one-hop attention adaptation, not a new general encoder or reproduced published baseline. |
| Reha / THGNN: typed updates/aggregation, cross-type attention | Relation-aware aggregation already exists. Separately replaceable raw histories enable our controlled objective, but separation alone is not a novelty claim. |
| KAIROS: predict current relation from earlier activity | Our head distinguishes observed/generated event-history compatibility; relation/action remains a current input. We do not train a relation-classification head. |
| ReadGraph / ExpGraph: snapshot relation fusion, consistency/prototype/evolution/meta-path objectives | Our unit is a strictly earlier individual-event neighborhood; the auxiliary contrast holds event and same slot fixed, replacing the other slot. These broad differences do not establish that no equivalent contrast has been published. |

The defensible contribution is **an evaluated event–other-history contrast adaptation and controlled comparison**, unless a focused later literature check supports a stronger novelty claim. M1's review supports these mechanism comparisons, not a global uniqueness theorem. No favorable detection result, causal attribution or new theoretical guarantee has been established. A closer equivalent method would narrow the claim rather than invalidate the ability to test this adaptation.

Rejected for the first design: irreversibly mixed recurrent memory (breaks clean replacement), multi-hop/recurrent/pretrained encoders (extra cost and confounding), learned entity vectors (identity-shortcut risk), timestamp corruption (extra reconstruction complexity), adversarial negatives and broad tuning (M5 scope). These are revisitable research choices, not missing prerequisites.

## 9. Completion and next work

- [x] Previous findings/interfaces reviewed; settled M3 and accepted M4 preserved.
- [x] One initial design with exact input paths, dimensions, empty states, history policy, attention/fusion/head and gradient policy specified.
- [x] Event/donor distributions, bounded failures, whole-slot interventions, common eligibility and controls specified.
- [x] Loss derivation, core pseudocode, conditional arguments and downstream implementation/review obligations recorded.
- [x] Concrete reference-relative taxonomy criteria and implication limits recorded; 5.5's design-stage review started.
- [x] Machine readings, pinned starting source/runtime, license/reuse scope and unverified runtime smoke gate distinguished.
- [x] Numerical budgets, validation exposure, failure reserve, ledger and M6 handoff recorded before trials.

**5.1 design is delivered.** This issue produces a design specification, not working code: no model, sampler, environment installation, fit or real-test access occurred. Documentation checks are recorded below. Independent review/acceptance is pending; GitHub issue closure is left until review is recorded. The project owner authorized committing and pushing the design documentation after its local delivery.

**Next authorized scope would be 5.2:** implement the raw-state/context/donor contract with independent fixture oracles. Then 5.3 builds the isolated runtime and reference, followed by 5.4 controls; 5.5 audits alongside them. Runtime smoke checks, measured feasibility and code-linked correctness are explicit downstream gates, not falsely completed 5.1 evidence. Full M5 acceptance still requires 5.2–5.6 and the milestone exit checklist.

### Documentation verification — 7 November 2026

- Checked all **105 local document links**, including targeted heading anchors, across the ten changed Markdown files: no missing targets.
- Recomputed the 33-dimensional current input, 21-dimensional token, 111-dimensional relation slot, 254-dimensional head input and parameter formula `20521 + 8*(role_entries + department_entries)` independently; budget arithmetic is 12 + 32 + 8 + 12 = 64 hours.
- Rendered the detailed issue and main M5 report locally using Markdown plus MathJax: **eight display equations, zero parser errors**; inspected the equation sheet and report layout. This is syntax/layout evidence, not a mathematical proof.
- Attempted GitHub's unsaved comment/file previews: that session displayed raw math delimiters rather than typeset equations, so **GitHub rendering is not certified by this check**. Both temporary drafts were discarded; no comment, file change or commit was published. Recheck actual GitHub typesetting when publishing the reviewed docs; local rendering alone does not replace that check.
- `git diff --check` passed. Only documentation changed; M4 tests were not rerun, no neural package/model was installed and no training or held-out scoring occurred. Existing implementation evidence remains historical M4 evidence.

### GitHub rendering repair

The published page exposed four rejected display equations: GitHub reported that `operatorname` was not allowed. Replaced those named functions with upright `mathrm` text, preserving their definitions and mathematical meaning. Escaped cardinality pipes in the D7 table row so its four columns remain intact. The earlier local MathJax result did not validate GitHub's macro restrictions.

The dependency-free `python3 tools/check_docs.py --self-test` check now detects this macro, literal less-than signs in math, unbalanced braces/environments/fences, nested delimiters and inconsistent table columns. A staged-content pre-commit hook and GitHub Actions run the check. This is a guard against known failures; actual GitHub typesetting still needs visual inspection and raw/error output is a failed check.

**Published verification:** checked revision `2181eb9` in a fresh GitHub browser session after typesetting completed. The complete rendered document contained zero raw display equations and zero renderer error messages. Visually inspected attention/head and BCE/group-loss formulas; the D7 row retains four cells. Initial raw output during page loading was not treated as success. Source checks passed on all 52 Markdown files, including regression cases; the installed staged-content hook also passed during commit.

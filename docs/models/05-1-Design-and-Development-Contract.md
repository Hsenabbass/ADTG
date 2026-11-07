# 5.1 — Model design and development contract

[M5 plan](../../Plan/Milestones/05-Model-Development.md) · [M5 report](../milestones/05-Model-Development.md) · [Issue #31](https://github.com/Hsenabbass/ADTG/issues/31)

**Status:** Initial design documented; implementation and experiments have not started. Independent review and acceptance remain pending; the GitHub issue remains open.

**Updated:** 7 November 2026. **Contributor:** Codex (review, design and documentation). Human implementation/review assignments remain open.

<a id="1-decision-in-plain-language"></a>

## Purpose and reading route

We want to test whether **explicitly teaching a model to connect different kinds of earlier activity improves event anomaly detection**. Giving it both kinds of history is already possible; our question concerns the extra training objective.

This issue defines the model, its mathematics and its development budget before implementation. This rewrite changes the explanation and organization only. All current settings—including the 24h window and 32-record limit—remain unchanged for a separate design review.

| M5 issue | Goal |
|---|---|
| 5.1 | Specify what to build, how it works and the development limits. |
| 5.2 | Implement earlier-history retrieval and artificial training examples. |
| 5.3 | Build the reference model, trainer and repeatable saved checkpoints. |
| 5.4 | Add cross-relation training and matched comparison variants. |
| 5.5 | Check correctness, shortcuts and taxonomy alongside development, starting in 5.1. |
| 5.6 | Run pilots/full readiness checks and deliver the M6 package. |

Read the pipeline below in order. The expandable specifications preserve exact implementation settings and mathematical obligations without interrupting the walkthrough.

**Scoring:** describe the event → retrieve earlier records → encode them → weight their relevance → combine summaries → return one anomaly score.

**Training:** construct observed/altered examples → calculate penalties → update model weights, while keeping generated examples out of observed history.

**Running example:** Alice connects a removable device to PC-7 on Monday at 09:00. This is an illustrative event, not a measured CERT result.

<a id="2-objects-information-and-history"></a>

## Step 1 — Describe the event and the available information

One event is one action, such as Connect, rather than a complete session. There are two relation families: **session** (Logon/Logoff) and **device** (Connect/Disconnect).

Write the event as $`e=(u,v,t,r,a,c)`$:

| Symbol | Meaning | Example |
|---|---|---|
| u, v | User and computer, in separate identity namespaces | Alice, PC-7 |
| t | Source-calendar time | Monday 09:00 |
| r, a | Relation and valid action | Device, Connect |
| c | Initial role and department | Alice's December 2009 directory context |
| D_t | Genuine observed events strictly before t | Earlier session/device actions |
| θ | Learned model parameters | Weights adjusted by training |
| η | Preparation settings fitted on training only | Category vocabulary and feature scales |

Keep history, learned parameters and preparation settings separate. Labels, incident IDs, later directory snapshots and `file_tree` are excluded from model inputs. IDs identify graph connections; their numerical size is not predictive information. Timestamps have no confirmed timezone.

The replay assumption is that permitted fields are available when their event is observed. Every simultaneous event reads the same earlier state; events at 09:00 cannot supply history for one another.

## Step 2 — Retrieve six groups of earlier records

For each relation, retrieve three non-overlapping **channels** (groups of records):

| Channel | Records relevant to Alice → PC-7 |
|---|---|
| Pair | Alice's earlier actions involving PC-7 |
| User remainder | Alice's earlier actions involving other computers |
| Computer remainder | Other users' earlier actions involving PC-7 |

Two relations × three channels = **six channels**. Pair events are excluded from the remainder channels to avoid counting them twice.

**Current setting:** take the latest 32 records in each channel from the previous 24 hours, in canonical chronological order. That is at most **192 records per target**, not 32 total. A historical time t′ must satisfy:

```math
 t-86400\le t'\lt t.
```

86400 is one day in seconds; the strict upper bound excludes simultaneous events. Denote the retained set for relation ρ and channel j by $`B_{\rho,j}(e)`$. Fixed canonical ordering resolves cutoff ties; initial retrieval uses no random neighbor sampling.

The model also receives summaries computed before the 32-record truncation:

- **Counts:** all earlier events in each inclusive user/computer/pair scope over 1h and 24h, using [t−W, t).
- **Elapsed time:** time since the latest event in each scope/relation, even if older than 24h.
- **Availability indicators:** whether earlier history ever existed, and whether each detailed channel currently contains records.

**Example:** Friday's records are outside Monday's detailed window. The model may know that the last pair login was three days ago, but it cannot examine Friday's full sequence. Older summaries do not restore discarded detail.

Training across many days teaches general patterns. Retrieval supplies the specific evidence for one prediction. Warmup supplies history before the first training target without updating weights: its final day can supply detailed records, while earlier days can establish last-seen timestamps and observed identities.

**Reason and limit:** 24h aligns with existing daily counts and bounds raw-state cost; 32 limits encoding cost. Neither is established as best or sufficient. Longer dependencies and the Monday/Friday gap remain limitations to discuss separately; this rewrite does not select a new policy.

A new entity has zero counts, missing elapsed times and false availability indicators. An old inactive entity can have an elapsed value but no recent records. Both receive a score; absence of history adds no fixed anomaly penalty.

## Step 3 — Turn the current event into a query

A **vector** is a list of numbers. An **embedding** is a learned vector representing a category, such as Connect or a department. Calendar features describe cyclic time, so midnight can be close to 23:59.

Collect the current action, relation, role, department and calendar features into a 33-number vector $`x_e`$. Convert it to a 32-number vector $`q`$:

```math
 q=\tanh(W_xx_e+b_x).
```

- **W_x:** learned coefficients that mix the 33 inputs into 32 outputs.
- **b_x:** a learned offset for each output.
- **tanh:** a smooth function that maps each resulting number between −1 and 1.
- **q:** the learned description of the current event. It will ask which historical records matter, hence the name **query**.

For a tiny illustration, one output could be tanh(0.8x₁ + 0.4x₂ + 0.3x₃ + 0.1). If the three inputs are (1, 0.5, −1), the sum is 0.8 and its output is about 0.66. These coefficients are illustrative; training learns the real ones. Individual coordinates have no assigned meaning such as “suspiciousness.”

Encode each historical record too, using its action/relation, calendar, age, endpoint relationships and recurrence. For each record i, produce a **key k_i**, used to calculate relevance, and a **value v_i**, the information it can contribute. Their exact features and transformations are in specification A.

## Step 4 — Summarize each channel using attention

**Attention is a learned weighted average.** Its purpose is to let different current events use the same available history differently. It does not retrieve excluded records or establish causal explanations.

First calculate a match number for each record:

```math
 m_i=\frac{(q+g_{\rho,j})^Tk_i}{\sqrt{32}}.
```

The query q describes the current event. The learned vector $`g_{\rho,j}`$ adjusts it for this relation/channel. The dot product multiplies corresponding query/key numbers and sums them; division by √32 controls scale. A larger match means stronger alignment of these learned representations.

Next convert the matches into weights and combine the values:

```math
 \alpha_i=\frac{\exp(m_i)}{\sum_{l\in B_{\rho,j}(e)}\exp(m_l)},
 \qquad z_{\rho,j}=\sum_{i\in B_{\rho,j}(e)}\alpha_iv_i.
```

Here exp is the exponential function. Dividing by the sum makes the weights α nonnegative and sum to one. The result z is a 32-number channel summary.

**Example:** match numbers (2, 1, 0) give weights about (0.67, 0.24, 0.09). The summary is 0.67v₁ + 0.24v₂ + 0.09v₃. These are illustrative weights, not a rule assigning importance to a particular action.

Repeat independently for all six channels. An empty channel returns a zero vector and an availability indicator; do not compute a softmax over an empty set.

## Step 5 — Combine the summaries and score the event

For each relation, join its three channel summaries with its own counts, elapsed times and indicators. This creates one **111-number relation context**. The current event query has 32 numbers:

```math
 32+111+111=254.
```

A shared scoring network combines these 254 inputs through a 64-number intermediate layer, then returns one unrestricted number $`b_e`$, called the **logit**. ReLU, used in that layer, keeps positive values and sets negative values to zero. Specification A gives the exact network equation.

Convert the logit to compatibility p and anomaly score s:

```math
 p=\sigma(b_e)=\frac{1}{1+\exp(-b_e)},
 \qquad s_e=1-p.
```

The sigmoid σ maps the logit between zero and one. Higher p means greater compatibility under the training task; higher s means more anomalous. For example, p = 0.9 gives s = 0.1. **Neither is a calibrated attack probability.**

The two relation contexts remain separate until this final combination. There is no recurrent learned node memory: we retain raw records/summaries and encode them with current weights. This permits clean replacement of one relation and avoids gradients through an entire historical log. It is still a model with history, limited to one-hop neighborhoods rather than multi-hop paths.

<a id="3-contrasts-and-matched-variants"></a>

## Step 6 — Create the examples used for learning

Training teaches compatibility by comparing genuine observations with **artificial contrasts**. A contrast is an altered input, not a verified anomaly. Only genuine observations ever enter persistent history.

| Training task | Keep fixed | Change | Example |
|---|---|---|---|
| Event contrast | User, relation, action, time and initial attributes | Destination computer | Alice → PC-7 becomes Alice → another previously observed PC |
| Cross-relation contrast | Current event and same-relation context | Entire other-relation context | Keep Connect/device history; replace session history |

Use one event contrast per target. Choose the different computer uniformly from computers observed strictly earlier. If none exists, flip the action within its relation. Rebuild both contexts after an endpoint change. No timestamp corruption or future-activity checks are used initially.

A **donor** supplies a replacement history from another earlier-observed pair. Require matching history availability and approximately similar activity volume, so absence/volume is not an easy discriminator. Examine at most 16 anchors; skip an unavailable auxiliary contrast and record why. Specification B defines remapping, matching, common eligibility and random streams exactly.

Replace the entire affected relation context—including counts, elapsed values, indicators and caches. Otherwise the original history could remain visible through another input. Preserve the current event, non-replaced context and observed state.

## Step 7 — Calculate the training penalty and compare variants

A **loss** is a penalty the optimizer tries to reduce. For an observed-task example, penalize low compatibility with −log(p). For an altered-task example, penalize high compatibility with −log(1−p).

The event task uses one observed/altered pair. The auxiliary task uses one genuine/replaced pairing. Their combination is:

```math
 L=L_{\mathrm{event}}+\lambda L_{\mathrm{cross}}.
```

Lambda controls the auxiliary term's weight: initially 0 for the reference and 0.5 for the proposed model. This is a loss coefficient, not a guarantee of a particular fraction of gradient influence. The auxiliary task intentionally repeats the observed-positive term.

| Trained variant | Training difference | Question |
|---|---|---|
| Reference | Event loss only; both genuine relation contexts | What does the same-information model learn without the extra task? |
| Proposed | Add other-relation replacements | Does explicit cross-relation training help? |
| Same-relation auxiliary | Replace same-relation history instead | Could generic extra training explain a gain? |
| Shuffled training | Disrupt other-history alignment throughout training | Does genuine alignment matter? |

All four have the same architecture and ordinary evaluation inputs. Inference-only disruption is an additional diagnostic of a trained proposed checkpoint, not a fifth fit. Specification B gives the exact control inputs; specification C defines the group loss and its derivative.

## Step 8 — Train in time order, then evaluate a frozen checkpoint

An **epoch** is one complete pass over training. Start each epoch by resetting history and replaying warmup without optimization. For each complete timestamp group:

1. Read the unchanged earlier state and form every observed/contrast input.
2. Calculate group-normalized losses and gradients with unchanged model weights.
3. Commit only the group's genuine events to observed history.
4. Take one optimizer step, adjusting the weights, and clear gradients.

Large groups may use pieces of at most 64 targets to limit memory, but no state/weight update occurs between pieces. All four variants use this cadence. There is no learned hidden state carried between groups; historical encoder computations still receive gradients.

A **checkpoint** saves the learned weights and everything needed to reconstruct scoring. To evaluate one, use a separate frozen instance: reset → replay warmup and training without optimization → score validation in time order. The external evaluator joins labels and returns aggregate metrics; the detector never receives event labels.

Use two epochs. The zero-positive pilot uses epoch 2 without AP selection. Full readiness evaluates both epochs and selects higher pooled validation Average Precision (AP), with the earlier epoch winning an exact tie. AP measures ranking quality on observed validation events. Real test remains reserved for M6.

## Step 9 — Check the design and enforce the development budget

Correctness asks whether retrieval, replacement, training and replay obey their specifications. It does not prove good attack detection. Specification D records conditional arguments D1–D7 and their later implementation checks. Specification E defines taxonomy probes; they are separate from the model's single score.

| Initial limit | Value |
|---|---:|
| Architecture | One design; width 32; below 30,000 parameters |
| Required fits | 12 pilot + 4 full-readiness fits |
| Full-validation selection candidates | Eight: two epochs × four full fits |
| Total compute ceiling | 64 sequential hours, including diagnostics and repairs |
| Process-tree RAM / incremental storage | 8 GiB / 6 GiB |

These are ceilings, not measured feasibility. The first mechanics/reference runs must measure cost before full runs. Hitting a cap returns to design review; it does not permit partial validation, omitted controls or hidden search. Specification F preserves all per-run limits, the isolated CPU runtime and the trial ledger.

## What 5.1 delivers and what happens next

5.1 delivers this design contract. No neural implementation, environment installation, fit or test scoring has occurred. Independent review remains pending. **Next is 5.2 history/contrast implementation**, followed by the reference and controls, with 5.5 checking alongside them.

The design is an adaptation for testing an event–other-history objective. Typed aggregation already exists; global novelty and detection benefit are unproved. The current history policy, size and training settings remain starting choices. Reconsidering them is separate design work; this readability rewrite changes none of them.

M6 owns fair tuning of all three classical baselines and learned comparisons, final evaluation and trial accounting. M8 owns reproduction on another machine. M3's useful-gain threshold and any required instructor constraint approval remain open before their dependent decisions.

## Specifications and evidence

Open these when implementing or reviewing the corresponding step. They are part of this same canonical issue record.

<details>
<summary>A. Exact inputs and scoring network</summary>

### Input sizes and transformations

| Input | Exact size/settings |
|---|---|
| Current event x_e | Action embedding 8 + relation 4 + role 8 + department 8 + calendar 5 = 33 |
| Historical record y_i | Action 8 + relation 4 + calendar 5 + age 1 + endpoint bits 2 + recurrence 1 = 21 |
| Relation context z_ρ | Three 32-number summaries + six counts + three elapsed + three ever-observed indicators + three retained-channel indicators = 111 |
| Head | Current query 32 + two relation contexts = 254; affine 254 → 64, ReLU, affine 64 → 1 |

Calendar uses hour sine/cosine, weekday sine/cosine and weekend indicator. Historical age is log(1 + age in seconds)/log(86401). Endpoint bits indicate whether the historical user/computer equals the target's. Counterpart recurrence is log(1+n)/log(1+N): n counts that token's counterpart in the full 24h channel and N is channel size; pair recurrence is one. Compute these before truncation. Historical tokens have no role/department input.

The 18 continuous summaries use log1p → zero imputation for absent elapsed → population standardization fitted on training only. Keep indicators unscaled. Use separate full/pilot preparation; category vocabularies have separate missing/unknown entries. Age/recurrence use their fixed formulas without fitted scales. No double transformation.

For historical token i, shared learned affine maps give:

```math
 h_i=\tanh(W_yy_i+b_y),\qquad
 k_i=W_kh_i+b_k,\qquad v_i=W_vh_i+b_v.
```

Each vector has 32 entries. Query offsets g are channel-specific; all other encoding maps are shared across relations/channels. The exact head is:

```math
 b_e=w_2^T\mathrm{ReLU}
 (W_1[q,z_{\mathrm{session}},z_{\mathrm{device}}]+b_1)+b_2.
```

Brackets mean concatenation; W₁ has shape 64 × 254 and w₂ has 64 entries. Each relation's three summaries and its own engineered features form its context; no branch reads the other's history. Only current attributes enter q.

Parameter count is $`20521+8(R_c+D_c)`$, where R_c/D_c include missing/unknown role/department entries. No ID embeddings, dropout, normalization layers, pretrained weights or extra head are included. Use float32 scores exported as float64; permit rounded [0,1] outputs. Use stable softmax and logit-based loss.

**Feature matching:** all learned variants have identical genuine evaluation inputs. Isolation Forest already has the same current raw fields, all-prefix elapsed/masks and inclusive 1h/24h counts, but categorical encoding differs and it has no ordered-token encoder, recurrence input or retained-channel indicators. Disclose that representation difference. Changing destination rebuilds both slots and all affected features; replacing history rebuilds only the affected slot. Preserve M4 outputs; no baseline rerun is required here.

For a finite relation set ℛ, head size becomes 32 + 111 times the number of relations. Adding relations requires specifying which other slots to replace and reviewing eligibility/cost; it is outside the initial experiment.

</details>

<details>
<summary>B. Exact donor and comparison rules</summary>

### Donor construction

1. From the strictly earlier warmup/training prefix, uniformly propose up to 16 distinct observed anchor pairs without replacement. Both donor endpoints must differ from the target's.
2. Build the donor slot at the target's actual time; do not shift timestamps. Require identical three inclusive ever-observed indicators and three retained-channel indicators, equal inclusive 24h count bins floor(log₂(1+c)) for each scope, nonempty retained history, valid earlier records and a different remapped fingerprint.
3. Map the donor's central endpoints to the target's. Injectively map all other endpoints to distinct anonymous typed local identities, preserving recurrence and excluding central identities. Recompute membership bits/recurrence. Keep calendar/age; use donor counts and last-seen summaries. No donor ID values enter the head.
4. Replace tokens, counts, elapsed, indicators and derived caches together. Take accepted donors in proposal order. Record pool/proposal/acceptance counts and rejection reasons; insufficient donors means skip the auxiliary term. This bounded sampler need not find every available donor.

Fingerprint the remapped ordered records (integer nanosecond times, relation/action, canonical local IDs) plus raw inclusive counts, last-seen times and indicators using SHA256 over compact canonical JSON; exclude weights/transformed floats. Matching controls availability and coarse volume, not equal difficulty or all marginal statistics.

### Common targets and controls

Auxiliary targets must have both retained relation slots, two distinct other-history donors (also distinct remapped fingerprints) and one same-history donor. Use this same target population for proposed, same-relation and shuffled auxiliaries; retain event training/scoring for all targets. Report exclusions by relation. One negative contributes per auxiliary target:

| Variant | Event-loss contexts | Auxiliary positive / negative |
|---|---|---|
| Reference | Genuine | None; λ = 0 |
| Proposed | Genuine | Genuine / first other donor; λ = 0.5 |
| Same-relation auxiliary | Genuine | Genuine / same donor; λ = 0.5 |
| Shuffled training | Disrupted other slot | First other donor / second other donor; λ = 0.5 |

Shuffle every other-history training path, including corrupted-event endpoints with their own rebuilt donor plan; preserve same-relation history. Outside common eligibility, still disrupt event-loss inputs if one donor exists; otherwise use genuine history and count the exception. Ordinary evaluation is genuine. Inference disruption uses only earlier replayed observations, changes no state and saves separate diagnostics. Broader-eligibility proposed fits are optional and excluded from the initial budget.

### Random streams

Pair initialization/event-corruption streams across variants. Separate same-donor, other-donor and diagnostic streams. Key each by seed, namespace, epoch, event identity, hypothetical endpoint/action fields and purpose; compact UTF-8 JSON → SHA256 → first 16 bytes as unsigned big-endian integer → NumPy Generator(PCG64). Never use Python's randomized hash. This prevents extra donor draws from changing event/init randomness or shared eligibility.

</details>

<details>
<summary>C. Exact loss, optimizer and checkpoint procedures</summary>

### Exact penalty and interpretation

Let y = 1 mean the task's positive input and y = 0 its generated negative, never a CERT incident label. For logit b:

```math
 \mathrm{BCE}(b,y)=\mathrm{softplus}(b)-yb,
 \qquad \frac{\partial\mathrm{BCE}}{\partial b}=\sigma(b)-y.
```

Softplus(b) = log(1+exp(b)), evaluated stably. It equals −log(p) when y = 1 and −log(1−p) when y = 0. Differentiating gives σ(b)−y. Thus gradients push positive compatibility up and negative compatibility down.

For timestamp group G, common auxiliary subset A_G, changed event ẽ and the variant's auxiliary inputs +/−:

```math
\begin{aligned}
 L_G={}&\frac1{|G|}\sum_{e\in G}
 [\mathrm{BCE}(b_e,1)+\mathrm{BCE}(b_{\widetilde e},0)]\\
 &+\lambda\frac1{|A_G|}\sum_{e\in A_G}
 [\mathrm{BCE}(b_e^{+},1)+\mathrm{BCE}(b_e^{-},0)].
\end{aligned}
```

Define the auxiliary term as zero for empty A_G. This preserves M3 with one event and one auxiliary contrast. The repeated positive is intentional. One step per group weights training units by group; it is not an exact full-dataset averaged gradient.

**Conditional probability interpretation:** for fixed positive/negative densities f₊/f₋ with equal class weighting, minimizing expected BCE pointwise gives p* = f₊/(f₊+f₋) wherever the denominator is positive. Differentiate −f₊log(p)−f₋log(1−p); the stationary point has positive curvature. Auxiliary repeated positives/mixtures change effective weights/densities. This concerns the contrast task, not attack calibration, convergence or improved AP.

### Optimizer and lifecycle

AdamW: learning rate 0.001, weight decay 0.0001, betas (0.9, 0.999), epsilon 1e-8, global gradient-norm clip 1.0; two epochs; seeded PyTorch default initialization with identical initial state dictionaries across paired variants. No schedule or data shuffle. Group-normalized gradients accumulate over at most 64-target pieces at fixed weights/state. Precompute group eligibility counts; never optimize or commit observed state between pieces.

```text
RETRIEVE(event, earlier_state):
  require valid canonically ordered records and strictly earlier timestamps
  read the six channels and declared summaries; build separately owned slots
  return current attributes and slots without changing state

TRAIN(epoch):
  reset; replay warmup without optimization
  for each complete chronological training timestamp group:
    form every genuine/contrast input using unchanged state and weights
    compute normalized losses/gradients
    commit only genuine observed records; take one clipped optimizer step
    clear gradients
  save weights, settings and provenance

EVALUATE(checkpoint):
  create separate frozen instance; reset
  replay warmup and training without optimization/preparation fitting
  score each validation group, then commit its genuine records
  external evaluator joins labels; return aggregate metrics and costs

REPLACE(slot, donor):
  return a fresh remapped donor slot with all its derived features
  preserve current event, every other slot and persistent state
```

Records are constants, but current encoder computations receive gradients. No backpropagation through recurrent history and no learned-embedding caches across updates/checkpoints. Identify raw deterministic caches by state/configuration.

Save weights, preprocessing/vocabularies, configuration, epoch, seeds/RNG identities, code revision/patch hash, source/data/manifest hashes, packages/device/precision/threads and parameter count. Resume is unsupported; failures/nonfinite/incomplete predictions invalidate a run and require charged clean restarts. Dynamic state is reconstructed by replay. Same-stack reload targets atol=1e-6, rtol=1e-5 with identical event identities/counts; inspect ranking/ties and metric differences too. Seeds alone do not promise cross-platform equality.

</details>

<a id="5-conditional-correctness-arguments-and-review-obligations"></a>

<details>
<summary>D. Conditional correctness claims</summary>

These are author-checked design arguments, not code certification. Conditional on validated ordered inputs, fixed θ/η and faithful implementation:

| ID | Claim and argument | Required later check / limit |
|---|---|---|
| D1 | Causal access: induction over groups; each reads unchanged earlier state, then commits genuine records. Retrieval/donors filter strictly earlier times. | 5.2 oracle/future/group tests and 5.3 integration. Refitting θ/η after changing training data is outside this claim. |
| D2 | Isolation: each slot depends only on its relation and fixed current attributes. Fresh replacement writes neither other slots nor observed state. | 5.2/5.4 whole-input/cache/state comparisons. Endpoint corruption intentionally rebuilds both slots. |
| D3 | Termination/scoring: a different destination or valid action flip supplies an event contrast; donor proposals stop at 16; empty attention returns zero. | 5.2 first-event/shortage fixtures; 5.3 numerical failures. Finite inputs do not ensure finite optimized weights. |
| D4 | Reference reduction: with identical initialization, streams, arithmetic and cadence, λ = 0 leaves identical event gradients/updates, by induction. | 5.4 zero-weight parity and capacity/steps/eligibility audit. Positive λ should change weights. |
| D5 | Replay: identical prefix/configuration/frozen θ/η reproduces raw-record/summary state by induction, independent of earlier training weights. | 5.3 fresh-process checkpoint/mode/state checks; use numerical tolerances. |
| D6 | ID invariance: typed bijections preserving order/metadata preserve equality, membership, recurrence and counts, hence genuine-input scores. | 5.5 renaming fixtures; hold hypothetical inputs fixed rather than resampling. Does not eliminate population/role shortcuts. |
| D7 | Attention cost O(3\|ℛ\|Kd²), d=32: at most 3\|ℛ\|K tokens. Indexed raw storage O(N24h + observed scoped keys), excluding loaded tables. | 5.2 indexing and 5.6 measured resources. Full-window retrieval/recurrence still costs work; no O(K) total retrieval claim. |

Core failures require repair or a justified narrowed claim before dependent runs. Detection/calibration/convergence/causation guarantees remain unclaimed. M3's dependent-data bootstrap interpretation remains approximate.

</details>

<details>
<summary>E. Taxonomy diagnostic definitions</summary>

A **predicate** is a stated true/false criterion relative to a reference. These initial diagnostic predicates support probes; they are neither supervised CERT classes nor four outputs of the network.

| Flag | Initial criterion |
|---|---|
| S | No same-relation directed-pair event in the previous 24h. |
| T | High weekday/hour surprisal given user/relation. |
| C | High action surprisal given relation/initial role/department, excluding pair identity. |
| R | High action surprisal given relation, latest other-relation pair action and elapsed bin: (0,1h], (1h,8h], (8h,24h], older. No earlier other-pair event means unknown. |

For T/C/R, fit separate full/pilot reference counts on training targets only, using causal pair histories for R:

```math
 \widehat P(k\mid g)=\frac{n_{g,k}+1}{n_g+B},
 \qquad U(e)=-\log\widehat P(k_e\mid g_e),
 \qquad F(e)=\mathbb I\{U(e)>\tau\}.
```

Here k is an outcome, g its tabled conditioning group, n its training count, B the number of outcomes (168 weekday/hour bins for T, two valid actions for C/R). Add-one smoothing avoids zero probabilities; rarer outcomes have larger surprisal U. F is one when U exceeds threshold τ. Unseen groups back off to relation frequencies with the same smoothing; absent relation support means unknown.

For each predicate/relation, τ is the smallest observed training surprisal whose cumulative fraction reaches 0.99. Use strict >, record ties, exclude unknown R, and leave thresholds/flags unknown if calibration is empty. These descriptive references enter no loss, primary score or checkpoint selection; they establish no 1% false-alert guarantee. Hold fitted references fixed in future-perturbation checks.

All 16 binary S/T/C/R patterns remain conceptually available; unknowns lie outside that complete-information table. Counting 2⁴ proves neither independence, realizability nor occurrence. S does not imply C: a new pair can perform a frequent role/action combination. R's one-event reference is narrower than the encoder's multi-event history. In 5.5, keep a 16-row tested/coupled/unsupported table and preservation checks; do not manufacture pure classes or equate these flags with incident labels.

</details>

<a id="7-runtime-reuse-and-numerical-development-budget"></a>

<details>
<summary>F. Exact runtime, budget and trial ledger</summary>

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

Every failure/abandoned run consumes budget. Measure optimization, retrieval, replay, evaluation, I/O and memory on fixtures/reference pilot before full fits. If the matrix exceeds caps, stop and revise prospectively; do not omit populations/controls. Unspent reserves are not search permission. Keep data/predictions local and preserve M4 artifacts.

**Append-only JSONL ledger:** trial/parent/purpose; code+patch, source/data/manifest/preprocessing/configuration hashes; namespace, variant, seed, epoch and random streams; parameter/input/contrast/eligibility counts; status/times/failure/retry; per-stage/total cost and peak memory; device/precision/threads; checkpoint/prediction/artifact hashes; every evaluator call, metrics/undefined reason, selection/exclusion decision and remaining budget. Keep failed attempts when retrying.

M6 receives this cumulative history, including M4 settings and M5 checkpoint exposure. Candidate later dimensions remain learning rate, λ, K and possibly width after affordability review; no sweep is started here. Record the useful-gain threshold and required constraint approval before dependent commitments.

</details>

<a id="prior-work-review"></a>

<details>
<summary>G. Prior-work review and scope</summary>

| Foundation | Consequence for this design |
|---|---|
| [M1 report](../milestones/01-Research-Foundations.md), [paper/source review](../research/01-1-Paper-Review.md), [hypothesis](../research/01-2-Main-Hypothesis.md) | Typed aggregation already exists. Reha/THGNN combine typed activity; KAIROS predicts relation; ReadGraph/ExpGraph model relation fusion/evolution. Our strictly earlier event–other-history replacement task is an evaluated adaptation; uniqueness is unverified. FusionITD/LAN remain follow-up leads. |
| [M2 report](../milestones/02-Data-Feasibility.md), [contents](../data/02-1-Contents-and-Graph-Mapping.md), [selection](../data/02-2-Access-and-Selection.md) | CERT r5.2 user→computer session/device, local use and weak/synthetic labels. Every device event already has earlier pair session activity; only 447 users have device events. Missing-login rules are insufficient. |
| [M3 report](../milestones/03-Study-Design.md), [task](../protocol/03-1-Task-and-Splits.md), [comparisons](../protocol/03-2-Evaluation-and-Comparisons.md), [interface](../protocol/03-3-Interface-Spec.md) | Preserve approved chronology, inputs, losses, controls, score, splits, metrics and taxonomy. |
| [M4 report](../milestones/04-Pipeline-and-Baselines.md), [4.1](../data/04-1-Canonical-Data-Pipeline.md), [4.2](../baselines/04-2-Baselines-and-Detector-Contract.md), [4.3](../baselines/04-3-Evaluation-and-Provenance.md), [4.4](../baselines/04-4-Integration-and-Runs.md), [verification](../../verification/issue44_verification.json), [setup](../../START_HERE.md) | Reuse data/features, guards/lifecycle, evaluator and provenance. Historical evidence: 116 tests/11 workers. Neural controller, checkpoint hook wiring, actual epoch/precision timing and sampler eligibility remain M5 work. |

The design review read these records, M5–M8 plans and relevant loader/feature/adapter/runner/test interfaces; it did not train, rerun historical tests or read held-out records. No evidenced prerequisite requires reopening M1–M4. Earlier planning repaired stale M4-active/UTC wording. M1/M2 final reviews and M3's usefulness/constraint-approval items remain visible, without invented approval.

Initial exclusions remain mixed recurrent memory (prevents clean replacement), multi-hop/pretrained/recurrent encoders (cost/confounding), learned entity vectors (identity shortcuts), timestamp corruption (reconstruction complexity), adversarial negatives and broad tuning (scope). Existing temporal/link-contrast ideas are reused without claiming reproduction of a named encoder; no external model repository is vendored.

</details>

<details>
<summary>H. Verification record</summary>

**Earlier evidence, 7 November 2026:** original design checks covered 105 local links, dimension/parameter/budget arithmetic and eight locally rendered equations. Local MathJax missed GitHub's rejection of `operatorname`; the published repair used `mathrm` and escaped table pipes. Revision `2181eb9` was checked in a fresh GitHub session after typesetting: zero raw display equations/error messages, visual attention/head/loss checks and a four-cell D7 row. Earlier unsaved previews remained unrendered and were not counted as success.

**This rewrite:** definitions/examples now precede equations; the main path follows scoring then training. Exact settings and obligations remain in expandable specifications. No design, implementation, experiment or approval changed. Rewrite checks passed: 94 local links (including existing anchors), all 52 Markdown files through `python3 tools/check_docs.py --self-test`, unchanged exact budget/runtime identities, and local rendering of both reports (14 display equations, zero parser errors). Inspected the walkthrough, expanded specifications and equation sheets; `git diff --check` passed. Actual GitHub visual verification is required before claiming this rewritten version is publication-verified. Historical rendering evidence above applies to its named revision, not automatically to this rewrite.

</details>

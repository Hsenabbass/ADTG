# 3.1 — Targets, earlier history and chronological splits

[Main M3 protocol](../milestones/03-Study-Design.md) · [Issue #22](https://github.com/Hsenabbass/ADTG/issues/22)

**Status:** Protocol decisions agreed by project owner; design complete. **Owner:** @akrabih. **Reviewer:** Project owner. **Decision date:** 4 November 2026. **Documentation updated:** 7 November 2026.

## Goal and route

Define **which events receive a score, what each score may see, and which time periods serve learning, selection and final evaluation**. Read: targets/labels → allowed features → earlier-history processing → partitions → frozen replay. [3.2](03-2-Evaluation-and-Comparisons.md) supplies losses/metrics; [3.3](03-3-Interface-Spec.md) supplies wire formats.

M1's [hypothesis](../research/01-2-Main-Hypothesis.md) and [review](../research/01-1-Paper-Review.md) motivate the comparison; [M2](../milestones/02-Data-Feasibility.md) supplies dataset findings. This is a contract, not implementation verification.

## Step 1 — Choose targets and interpret labels

Use CERT r5.2 session/device actions as directed user→computer events, with separate node namespaces. An event is one action, not a finished session. Preserve repeated pairs and score all four actions after warmup, including new entities. Training scores serve the loss; validation/test scores serve reported detection results. Keep background in evaluation.

| Relation family | Source | Action attribute | Full-stream events | Answer-key matches |
|---|---|---|---:|---:|
| `SESSION_EVENT` | `logon.csv` | Logon / Logoff | 1,810,070 | 848 |
| `DEVICE_EVENT` | `device.csv` | Connect / Disconnect | 836,984 | 2,452 |
| **Total** | Both streams | Four actions | **2,647,054** | **3,300** |

Full-collection counts, not split counts: 2,000 users, 2,004 computers, only 447 device users. Both ordinary activity and incidents are synthetic.

Join answer records by source log/relation and raw ID, then verify timestamp, user and computer. Store annotations separately, preserving incident/scenario IDs and multiple memberships without duplicate events. Matches can be preparation; unmatched background is not independently benign. Do not label whole insider histories/incident intervals, select clean training with labels, or remove suspicious history using scores/labels.

Common behavior is assumed useful for self-supervised learning even though incidents may occur during training. Missing action partners do not establish anomalies: logons may be missing or represent unlocks, and shutdown can omit disconnects. M2 found every device event had earlier pair session activity; all 2,452 labeled device observations followed a latest Logon. An absent-login rule is insufficient.

### Taxonomy defines questions, not classes

S = unusual structure, T = unusual time/frequency, C = unusual action/attribute compatibility, R = unusual alignment with earlier other-relation activity. All 16 binary combinations remain available: ∅; S/T/C/R; ST/SC/SR/TC/TR/CR; STC/STR/SCR/TCR; STCR.

The earlier 11-group exclusions assumed S implies C without establishing it. A new pair can have familiar timing/action/attributes. Keep S/ST/SR/STR and ∅ too. The framework proves neither independence, occurrence nor identifiability; ∅ is not proven benign. R and C can overlap; CERT labels do not identify these patterns. One scalar remains required, not 16 classes/four explanation scores. M5 defines probes/preservation checks; M6 evaluates observed events. Any exclusion requires scoped assumptions/reasoning/evidence, not sample absence or probe success alone.

## Step 2 — Define available current fields and history summaries

Write $`e=(u,v,t,r,x)`$: user u, computer v, timestamp t, relation r, permitted attributes x. Endpoints preserve pair/neighborhood structure; direction is a graph convention, not physical traffic flow. Raw IDs identify/order events only; node-ID spelling or magnitude is not predictive.

Permit action, source-calendar time, fixed December 2009 role/department and strictly earlier graph activity. Exclude later directory snapshots, psychometrics, decoy metadata and `file_tree`; the latter embeds identity and is not a physical USB identifier. Preserve missing attributes and define cold-start state without later activity. Timezone is unknown. Fields are assumed available on observation; collection delays have not been verified.

Use six named elapsed values: user/computer/pair × session/device. Each measures seconds since that scope's latest strictly earlier matching event. **Example:** a 09:07 device event after a 09:00 pair Logon has pair-session elapsed 420 seconds; the user's latest session on another PC may give a different user-session value. No previous event means missing plus a false indicator; a numeric zero placeholder requires that indicator. Record scopes/windows for counts and fit scales, imputations/vocabularies on training only, with missing/unknown categories.

## Step 3 — Process complete timestamp groups

Sort parsed timestamps by `(timestamp, relation_id, action_id, raw_id)` using fixed locale-independent raw-ID lexical order. Codes: session=0, device=1; Logon=0, Logoff=1, Connect=2, Disconnect=3. Invalid times/actions or duplicate `(relation, raw_id)` keys fail rather than silently dropping rows.

The tie-breaker makes execution repeatable, not a claim about real ordering. A 09:00 Logon and 09:00 Connect cannot use each other; a 09:00:01 event may see both.

```text
for each complete timestamp group:
  read unchanged state containing strictly earlier observed events
  form every score and applicable training loss
  commit genuine observed events in canonical order
  optimize only during training, after scores are formed
```

Batches contain groups, not a new information boundary. Advance group by group; stale batch-start state omits permitted history. A large group may be scored in chunks against unchanged state with commits delayed to its end. Never split a group across partitions/calls contrary to the complete-group contract.

Let H_same and H_other denote the two relation histories before t. A general detector scores Sθ(e given H_same,H_other); the graph models use s=1−pθ. The compatibility p describes observed/generated discrimination, not benign probability. The architecture must expose separately replaceable contexts; replacements preserve current event, same history and persistent state. Record/match history scope, lookback and sampling across graph variants.

**Observed state:** update causally in warmup, training and evaluation; retain incident-associated observations. **Parameters:** optimize only on training. **Annotations:** never enter features/state/loss/contrast selection; validation evaluator may return aggregate selection metrics. Future records, completed-day totals, final durations and synthetic examples are not observed history.

Missing other history is expected. Use an explicit empty representation/indicator, still score, add no fixed missing-history penalty, skip unavailable cross contrasts but retain event training/evaluation. Report availability and cross-training eligibility; distinguish never observed from excluded by retention. Warmup supplies context, not targets, annotations or a benign guarantee.

## Step 4 — Construct full chronological partitions

Warmup is **[2010-01-02 00:00:00, 2010-01-09 00:00:00)**. After warmup, let N count remaining combined-stream events. Boundaries are:

```math
 b_1=\lceil0.70N\rceil,\qquad b_2=\lceil0.85N\rceil.
```

Ceil rounds up. Advance each position to its timestamp group's end; assign training through b₁, validation through b₂, test thereafter. Fractions are approximate by event count, not days/users/relations. Reject empty partitions and record exact dates/counts. For example, a target boundary inside three simultaneous events moves past all three.

Fit preprocessing on training targets only; warmup/history updates are not fitting. Never assume the first 150 days are benign: M2 found 12 labeled session observations in January–May.

Version a manifest before model exploration: source checksums, protocol/order, boundaries, counts and complete membership. Keep data/memberships/labels local under [M2's use scope](../data/02-2-Access-and-Selection.md#source-access-and-credibility). Development loads warmup/train/validation only. Test integrity checks may verify schema/membership/hashes, not guide models/features. M2 previously inspected aggregate labels for dataset selection; reserve test against subsequent selection rather than claiming no exposure. Users/incidents may cross partitions; report coverage/overlap and do not imply unseen-user/attack-family generalization.

<a id="7-small-development-pilot"></a>

## Step 5 — Use the fixed pilot for mechanics

Targets are [2010-01-09, 2010-03-09), wholly inside global training, with all observed entities/relations/actions. Reuse warmup; split pilot targets 70/30 by count at whole groups. Preserve original event identities; fit pilot preprocessing only on pilot training and keep full/pilot namespaces separate.

[M4 preparation](../data/04-1-Canonical-Data-Pipeline.md) later measured 225,251 train and 96,521 validation targets, both with zero incident matches. Hence AP/AUROC are undefined: use predeclared schedules for learning mechanics/correctness/resources, not detection selection. Use full validation later; do not inspect labels for a better pilot. If a preparation cannot fit the interval or creates an empty partition, stop and record a timestamp/count-based revision before comparison.

## Step 6 — Reconstruct state for validation and testing

Parameters store learned behavior; dynamic state stores replayed observations. At every training epoch reset/replay warmup before training; do not carry later state backward. Training scores are not an unbiased deployment evaluation.

For **each candidate checkpoint**: separate frozen evaluation-mode instance → reset history/counts/caches → replay warmup + training without optimization → score validation causally → external evaluator joins labels and returns aggregate metrics. Turning gradients off does not reconstruct history previously built under changing weights. Cache only exactly equivalent checkpoint/preprocessing/history-prefix state.

Validation AP informs architecture/preprocessing/history/weight/checkpoint/threshold choices via the evaluator. Missing classes invoke 3.2's pilot/undefined rules, never label-guided split movement. Before test, freeze choices, evaluator, seeds, score direction and selected checkpoint. Reset/replay warmup + training + validation without optimization, then test; no refitting on validation or substituting the last epoch. Report insufficient test labels without retuning or choosing a favorable holdout.

**Handoff:** 3.2 defines the losses/comparisons/metrics; 3.3 implements this information boundary as schemas and APIs. M4's later checks are implementation evidence, not new protocol decisions. This rewrite preserves the approved task and splits.

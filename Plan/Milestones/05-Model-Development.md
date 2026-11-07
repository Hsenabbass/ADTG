# 05 — Version 1 model and pilots

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** 01 + 03; shared small-sample pipeline from 04 | **Next review:** Set when assigned

**Goal:** implement and validate a concrete cross-relation learning mechanism for event scoring.

## From simple baselines to learned graph models

M4 supplies the shared event tables and evaluation tools, plus EdgeBank, adapted MIDAS-R and Isolation Forest. None uses a learned graph encoder: EdgeBank/MIDAS-R process timestamped endpoint interactions; Isolation Forest uses flat features. These establish simple comparisons, not the complete evidence for our contribution.

M5 selects and prepares a learned temporal-graph encoder and history representation. Consider the reusable models/adaptations in the [CTDG link-anomaly paper review](../../docs/research/01-1-Paper-Review.md#learning-based-link-anomaly-detection), such as TGN, CAWN, TCL, GraphMixer and DyGFormer. These are candidates, not a commitment to implement all five or a claim that one is best. Start with the smallest suitable design and record its source/code version, adaptations, history access and resource needs.

The required central pair uses **the same encoder, features, eligible histories, fusion and scalar head**: the reference trains with `L_event` (`lambda=0`); the proposed version adds `L_cross`. Match capacity, selection effort and the other controls required by M3. A gain over the three simple baselines alone does not isolate the added objective's value.

Keep M5 focused on **one encoder** for the required reference/proposed pair and M3 controls. Share code across variants; start with simple eligible sampling and bounded history pilots. A broad architecture search is not required. Four trained variants across three seeds already imply at least 12 fits before tuning; inference disruption reuses a trained model. Additional matched-eligibility runs may be needed under M3 and must be budgeted.

Additional established learned baselines are optional. Record candidates during M5 if useful, but their selection, adaptation and checks may be completed in **M6.1**, before validation selection and the final freeze. They do not block M5 acceptance. They must have a reason, owner and bounded budget; document exclusions and information restrictions.

## Work

- [ ] Select the smallest initial encoder/history design and implement M3's agreed event/cross-relation losses, shared compatibility head and scalar score (`s = 1 - p`). Preserve separately replaceable relation contexts.
- [ ] Establish a reference model, then introduce the proposed mechanism so its effect can be isolated.
- [ ] Record any optional additional learned-baseline candidates for M6.1; keep them outside M5's required completion condition.
- [ ] Run small development experiments: verify learning, historical ordering, score behavior, and use of other-relation history.
- [ ] Compare manageable history policies. Check shortcuts involving types, identity, activity volume, or generated examples; investigate instability and cost.
- [ ] Record the chosen version, alternatives tried, and remaining hypotheses before larger comparisons.

**Open until investigated:** encoder architecture, context scope/history horizon, eligible contrast sampling, loss weight and training/search settings within [M3](../../docs/milestones/03-Study-Design.md). Self-supervised fitting, the loss forms and shared scalar score are settled. Start with simple valid sampling; adversarial sampling is not a prerequisite. Generated examples never enter observed history. The fixed pilot has no positives and supports mechanics/resources only; use full validation for label-informed selection.

**Parallel work:** model design can begin after 03 while 04 proceeds. Divide targeted pilots once the reference model works; use the same evaluator and change one interpretable factor at a time where appropriate.

**Done when:** the reference/proposed variants and required M3 controls run reproducibly, pass causal/interface checks, and have recorded development findings and configuration choices sufficient to begin M6.1. Favorable performance and optional additional learned baselines are not completion requirements.

**Handoff:** runnable proposed/reference variants, M3 controls, recorded configurations/versions and development findings for M6.1, plus any optional baseline candidates. Final benchmark readiness and selection are explicit M6 stages.

## Working record

- Next action: choose the smallest mechanism worth testing.
- Output/evidence links: —
- M4 handoff: reuse its checked pipeline, interfaces and evaluator; neural models, matched controls and taxonomy probes belong here. Retired optional score-component summary code is referenced in [M4's scope record](04-Pipeline-and-Baselines.md#scope-kept-for-later-milestones) for later review, not adopted as a requirement or validated explanation.
- Decisions / open issues: mechanism and implementation remain provisional.

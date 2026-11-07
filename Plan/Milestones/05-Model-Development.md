# 05 — Version 1 model and pilots

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** 01 + 03; shared small-sample pipeline from 04 | **Next review:** Set when assigned

**Goal:** implement and validate a concrete cross-relation learning mechanism for event scoring.

## From simple baselines to learned graph models

M4 supplies the shared event tables and evaluation tools, plus EdgeBank, adapted MIDAS-R and Isolation Forest. None uses a learned graph encoder: EdgeBank/MIDAS-R process timestamped endpoint interactions; Isolation Forest uses flat features. These establish simple comparisons, not the complete evidence for our contribution.

M5 selects and prepares a learned temporal-graph encoder and history representation. Consider the reusable models/adaptations in the [CTDG link-anomaly paper review](../../docs/research/01-1-Paper-Review.md#learning-based-link-anomaly-detection), such as TGN, CAWN, TCL, GraphMixer and DyGFormer. These are candidates, not a commitment to implement all five or a claim that one is best. Start with the smallest suitable design and record its source/code version, adaptations, history access and resource needs.

The required central pair uses **the same encoder, features, eligible histories, fusion and scalar head**: the reference trains with `L_event` (`lambda=0`); the proposed version adds `L_cross`. Match capacity, selection effort and the other controls required by M3. A gain over the three simple baselines alone does not isolate the added objective's value.

Select any additional established learned comparison models during M5, with a reason and bounded resource budget. Implement/adapt and verify their scoring interfaces and chronological behavior before their M6 runs. Document any omission or information restriction; do not postpone model construction until final held-out evaluation.

## Work

- [ ] Select the smallest initial encoder/history design and implement M3's agreed event/cross-relation losses, shared compatibility head and scalar score (`s = 1 - p`). Preserve separately replaceable relation contexts.
- [ ] Establish a reference model, then introduce the proposed mechanism so its effect can be isolated.
- [ ] Select and prepare any additional established learned comparison models; record versions, adaptations, budgets and exclusions for M6.
- [ ] Run small development experiments: verify learning, historical ordering, score behavior, and use of other-relation history.
- [ ] Compare manageable history policies. Check shortcuts involving types, identity, activity volume, or generated examples; investigate instability and cost.
- [ ] Record the chosen version, alternatives tried, and remaining hypotheses before larger comparisons.

**Open until investigated:** encoder architecture, context scope/history horizon, eligible contrast sampling, loss weight and training/search settings within [M3](../../docs/protocol/03-Main.md). Self-supervised fitting, the loss forms and shared scalar score are settled. Start with simple valid sampling; adversarial sampling is not a prerequisite. Generated examples never enter observed history. The fixed pilot has no positives and supports mechanics/resources only; use full validation for label-informed selection.

**Parallel work:** model design can begin after 03 while 04 proceeds. Divide targeted pilots once the reference model works; use the same evaluator and change one interpretable factor at a time where appropriate.

**Done when:** version 1 produces reproducible event scores and the proposed mechanism behaves as intended well enough for evaluation. Favorable performance is not a completion requirement.

**Handoff:** runnable proposed/reference variants, M3 controls, any selected additional learned models, recorded configurations/versions and development findings for 06. All selected comparison adapters must pass the shared data/history checks before final runs.

## Working record

- Next action: choose the smallest mechanism worth testing.
- Output/evidence links: —
- M4 handoff: reuse its checked pipeline, interfaces and evaluator; neural models, matched controls and taxonomy probes belong here. Existing optional score-component summary code is referenced in [M4's scope record](04-Pipeline-and-Baselines.md#scope-kept-for-later-milestones) for later review, not adopted as a requirement or validated explanation.
- Decisions / open issues: mechanism and implementation remain provisional.

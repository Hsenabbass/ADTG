# 05 — Version 1 model and pilots

**Status:** Waiting | **Owner:** Unassigned | **Reviewer:** Unassigned  
**Needs:** 01 + 03; shared small-sample pipeline from 04 | **Next review:** Set when assigned

**Goal:** implement and validate a concrete cross-relation learning mechanism for event scoring.

## Work

- [ ] Select an initial encoder, history representation, training objective, and scoring function using prior work and feasibility evidence.
- [ ] Establish a reference model, then introduce the proposed mechanism so its effect can be isolated.
- [ ] Run small development experiments: verify learning, historical ordering, score behavior, and use of other-relation history.
- [ ] Compare manageable history policies. Check shortcuts involving types, identity, activity volume, or generated examples; investigate instability and cost.
- [ ] Record the chosen version, alternatives tried, and remaining hypotheses before larger comparisons.

**Open until investigated:** architecture, separate heads, negative generation/adversarial sampling, history horizon, supervision, and score normalization. Any synthetic examples must remain distinguishable from observed history.

**Parallel work:** model design can begin after 03 while 04 proceeds. Divide targeted pilots once the reference model works; use the same evaluator and change one interpretable factor at a time where appropriate.

**Done when:** version 1 produces reproducible event scores and the proposed mechanism behaves as intended well enough for evaluation. Favorable performance is not a completion requirement.

**Handoff:** runnable model/reference variants and pilot findings for 06.

## Working record

- Next action: choose the smallest mechanism worth testing.
- Output/evidence links: —
- Decisions / open issues: mechanism and implementation remain provisional.

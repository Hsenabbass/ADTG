# Project plan

Updated: 17 November 2026

**Next team task.** On 18 November, run the [M6.1 AUB lab benchmark](../docs/evaluation/06-1-Comparison-Readiness.md#aub-lab-benchmark) for one epoch each at 10K, 25K and 50K training targets.

## Vision and direction

**Question:** Can explicitly learning dependencies across relation types improve event-level anomaly detection in heterogeneous temporal graphs, alongside structural, temporal, and contextual information?

For each selected observed event, produce an anomaly score using its properties and available earlier graph history. Cross-relation learning should capture cases where an event looks ordinary alone but is unusual given preceding activity of another relation type. For example, an ordinary network connection may be unusual given the server's preceding login activity. The relationship should be learned rather than prescribed as a rule.

Start experiments with **two relation types**, while designing the method to accommodate more. Two types can involve many historical events, node types, and paths. Cybersecurity is the initial experimental setting; the formulation remains generic. An anomaly score expresses deviation from learned behavior, not proof of an attack.

The intended contribution is the **cross-relation mechanism and evidence of its value**. Its novelty needs verification. The agreed [M3 protocol](../docs/milestones/03-Study-Design.md) fixes self-supervised objectives, one shared scalar compatibility head, event scores, splits, comparisons and metrics. Pooled AP is primary; a shared daily review budget of 50 is a supporting retrospective evaluation. M5 develops and verifies the encoder, histories and contrast sampler. M6 sets the experimental training schedule, tunes settings and compares model variants. Live deployment and calibrated attack probabilities are not established.

On 8 November the project owner agreed the task and requirements, the S/T/C/R controls and priorities, and the retrieval and representation policy in A–C. On 9 November the owner approved the starting architecture and objectives in D and the formal design and comparisons in E. The owner also approved the local CPU/GPU and donor-coverage preflight in F. Later run limits await measurements. [M5 design decisions](../docs/models/05-1-Design-and-Development-Contract.md#gate-a-approved)

## Mathematical foundation and credibility

**Standing project requirement, recorded 7 November 2026:** the study must have a precise mathematical foundation throughout its design, implementation, evaluation, taxonomy and final paper. This supports credible claims and makes future additions, including more relation types and probabilistic guarantees, easier to reason about. Formal reasoning is part of the method throughout the project, rather than a final writing exercise or an isolated M5 test phase.

State definitions, domains, assumptions, equations and core pseudocode before dependent implementation/experiments. Develop derivations and conditional correctness arguments with each component. Check numerical code against those specifications, distinguishing mathematical guarantees, statistical estimates and observed detection performance. Every substantive mathematical claim needs a derivation/proof, an applicable cited result, or an explicit unresolved status. The [documentation standard](../docs/DOCUMENTATION.md#mathematical-specification-and-evidence) defines how these records stay within the relevant issue files.

Use notation that can describe a finite set of relation types while keeping the approved two-relation experiment fixed. Define taxonomy criteria and distinguish possible flag patterns from realizable or observed anomalies. Specify sampling distributions and uncertainty assumptions; compatibility outputs and approximate bootstrap intervals do not automatically provide probability guarantees. Future guarantees require their own assumptions and justification. M3 remains operative and M4 historically complete; the owner permits reasoned revisions through the decision process in 5.1. No new proof or guarantee is claimed.

## Questions the work must answer

| Question | Main milestone |
|---|---|
| What do existing methods already learn, and what specifically would we add? | 01 |
| Which data and two relation types support a meaningful, feasible study? | 02 |
| Which events do we score, what history is available, and what counts as useful evidence? | 03 |
| Can we obtain trustworthy results from credible baselines? | 04 |
| Does the explicit mechanism add value beyond the same information in existing approaches? | 05–06 |
| When does it help or fail, at what cost, and which claims follow? | 07–08 |

## Execution milestones

Numbers show dependencies, not a rigid schedule. Reading, writing, and small diagnostic experiments continue throughout.

M5 follows the approved [5.1 design](../docs/models/05-1-Design-and-Development-Contract.md). The project owner closed 5.1. [5.2](../docs/models/05-2-Histories-and-Contrast-Sampling.md) delivered accepted causal replay, histories and contrast plans. [5.3](../docs/models/05-3-Reference-Training-and-Checkpoints.md) delivered the accepted event-only reference, training and checkpoint evaluation. [5.4](../docs/models/05-4-Cross-Relation-Objective-and-Controls.md) delivered the accepted auxiliary controls. [5.5](../docs/models/05-5-Correctness-and-Dependency-Probes.md) delivered the accepted integrated checks and dependency probes. [5.6](../docs/models/05-6-Pilots-and-M6-Handoff.md) completed Gate F and verified bounded readiness. [5.7](../docs/models/05-7-Runtime-Optimization.md) delivered accepted runtime improvements. M5 is complete under the accepted bounded readiness scope and the recorded strict-shuffle and joint-encoder dispositions. The earlier design and numerical budgets are historical. M3 stays operative. M6 still proceeds through comparison readiness → validation selection → reviewed freeze → held-out evaluation.

M4's single-configuration runs verify execution and provide starting measurements. M6 must fairly tune EdgeBank, adapted MIDAS-R and Isolation Forest alongside the learned models, accounting for prior trials before final freeze/testing. Teammate review of M4 is approved; independent reproduction on another machine is deferred to M8 by project-owner decision on 7 November 2026.

| ID | Milestone | Depends on | Current status |
|---|---|---|---|
| [01](Milestones/01-Research-Foundations.md) | Research foundations and contribution | Agreed direction | Ready — issues closed; awaiting final teammate review |
| [02](Milestones/02-Data-Feasibility.md) | Data and resource feasibility | Agreed direction | Ready — issues closed; awaiting final teammate review |
| [03](Milestones/03-Study-Design.md) | Task and study design | Findings from 01 + 02 | Complete — protocol agreed; implementation verification belongs to M4 |
| [04](Milestones/04-Pipeline-and-Baselines.md) | Shared pipeline and baselines | Agreed protocol from 03 | Done — verified development runs and teammate approval; cross-machine reproduction assigned to M8 |
| [05](Milestones/05-Model-Development.md) | Version 1 model and pilots | Findings from 01 + 02; approved 03; completed pipeline from 04 | Complete — bounded readiness accepted |
| [06](Milestones/06-Controlled-Evaluation.md) | Controlled evaluation | M4 supports 6.1A preparation; accepted M5 gates 6.1B integration onward | Waiting — four issues planned; no implementation/tuning started |
| [07](Milestones/07-Analysis-and-Extensions.md) | Analysis and extension decisions | Results from 06 | Waiting |
| [08](Milestones/08-Report-and-Release.md) | Report, reproduction, and presentation | Final evidence from 07; draft throughout | Waiting |

**Milestone 02 use condition:** CERT stays on local PCs for research under CMU's current [CC BY 4.0 listing](https://api.figshare.com/v2/articles/12841247). The older bundled agreement has not been confirmed superseded; retain notices and revisit terms before data uploads/distribution or a change of use. See the [recorded decision](../docs/data/02-2-Access-and-Selection.md#source-access-and-credibility).

M6's four-issue plan separates **6.1A independent preparation**, which can proceed alongside M5 after activation, from **6.1B integrated readiness**, which requires accepted M5. Validation selection, reviewed freezing and held-out execution follow in 6.2–6.4. Actual model-dependent settings remain provisional; any early classical search requires a reviewed predeclared fair allowance and cumulative trial accounting. See the [M6 plan](Milestones/06-Controlled-Evaluation.md) and [main report](../docs/milestones/06-Controlled-Evaluation.md). Creating the plans/issues starts no implementation.

## Working as a team of three

- Give each active milestone/subtask **one owner and a different reviewer**. Assign names, next action, and an effort/review date in its file before starting. Status: Ready, Active, Waiting, or Done.
- **Start in parallel:** one member reviews closest methods (01); another audits a small dataset sample (02); the third checks reusable implementations and compute/setup feasibility across 01–02. Bring findings together before finalizing 03.
- After agreeing a shared event format, split policy, and scoring/evaluation interface, divide pipeline/baseline/model work. Agree interfaces before separate implementations; integrate early on a small sample.
- At each work review, record the evidence, decision, blocker, and next action. Revisit earlier choices when findings require it. A milestone can finish with a justified pivot; it does not require favorable results.
- Keep configurations, code revisions, data versions, seeds, results, and member contributions traceable. Link actual work from the milestone files; avoid copying it into multiple plans.

## Scope and maintenance

Follow the [milestone documentation standard](../docs/DOCUMENTATION.md): maintain one detailed issue file per issue and one plain-language milestone report outside `Plan/`, linked from its plan. The [documentation index](../docs/README.md) links the main team reports for M1–M4 and active M5 and planning-stage M6 reports.

Aim for promising, reproducible comparisons that isolate cross-relation learning's value and costs. Report negative and inconclusive results honestly. Additional relation types, robust memory, calibration/false-alert control, and further datasets/domains are stretch goals after a stable version 1. Add an extension only with a question, resource budget, and evaluation plan.

This file is the current source of direction; milestone files hold execution details and decisions. Expand only near-term work. Earlier LaTeX proposals remain background; the [course requirements](../Guidelines/Project%20Regulations.pdf) govern deliverables. Update this overview if the core question or scope changes.

The planning approach uses small experiments and revisable scope, informed by [NIST's experimental-design guidance](https://www.itl.nist.gov/div898/handbook/pri/section1/pri14.htm) and [Google's ML planning guidance](https://developers.google.com/machine-learning/managing-ml-projects/planning). The team workflow is our adaptation.

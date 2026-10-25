# Issue 3.1 — Scored events, graph types, attributes and normality assumptions

**Status:** Proposed mathematical definition; pending team review.  
**Updated:** 25 October 2026.

Based on the approved [main hypothesis](01-2-Main-Hypothesis.md) and [paper review](01-1-Paper-Review.md). Dataset-specific mappings remain pending [Milestone 02](../../Plan/Milestones/02-Data-Feasibility.md).

## 1. Scored events

Following the continuous-time event formulation in [Learning-Based Link Anomaly Detection, §2](https://arxiv.org/pdf/2405.18050v2) and the typed formulation in [Reha et al., §3](https://openreview.net/forum?id=88tGIxxhsf), define the observed graph as an event sequence:

```math
\mathcal E=(e_i)_{i=1}^{N},
\qquad t_i\leq t_{i+1}\quad (1\leq i<N),
```

where

```math
e_i=(u_i,v_i,r_i,t_i,x_i),
\qquad r_i\in\mathcal R=\{A,B\}.
```

| Symbol | Meaning |
|---|---|
| $u_i,v_i$ | Source and destination entity identifiers |
| $r_i$ | Observed relation type |
| $t_i$ | Event timestamp |
| $x_i$ | Current-event attributes available at scoring time |

Repeated interactions remain distinct observations indexed by $i$.

Define the preceding same-relation and other-relation histories as subsequences of the observed stream:

```math
H_{i,\mathrm{same}}
=
(e_j)_{j:\,t_j<t_i,\ r_j=r_i},
```

```math
H_{i,\mathrm{other}}
=
(e_j)_{j:\,t_j<t_i,\ r_j\neq r_i}.
```

Both subsequences retain repeated events. They are restricted to observations available under the ordering and availability policy to be specified in Section 3.2.

Assign one anomaly score to each eligible observed event:

```math
s_i=S_\theta
\left(e_i\mid H_{i,\mathrm{same}},H_{i,\mathrm{other}}\right).
```

Larger scores indicate greater suspected abnormality. Ground-truth labels are excluded from scoring inputs.

For the initial scoring design, adopt the score convention used in [Learning-Based Link Anomaly Detection, §5.1](https://arxiv.org/pdf/2405.18050v2):

```math
s_i=
1-p_\theta
\left(e_i\mid H_{i,\mathrm{same}},H_{i,\mathrm{other}}\right),
\qquad p_\theta\in(0,1).
```

Here $p_\theta$ is a learned compatibility output. It is not assumed to be a calibrated probability of benignness. The encoder, prediction head and training objective are specified separately.

Historical memory or sampled neighborhoods may summarize the eligible histories; this notation does not require retaining or processing every preceding event.

## 2. Graph types and attributes

Let $\mathcal V$ denote the entity set and $\mathcal T$ the node-type set. Define a node-type mapping:

```math
\tau:\mathcal V\rightarrow\mathcal T.
```

Define the graph schema as the permitted source-type, relation and destination-type combinations:

```math
\mathcal C\subseteq
\mathcal T\times\mathcal R\times\mathcal T.
```

Every modeled event must satisfy:

```math
\bigl(\tau(u_i),r_i,\tau(v_i)\bigr)\in\mathcal C.
```

This schema formalizes our typed-event setting, motivated by [Reha et al.](https://openreview.net/forum?id=88tGIxxhsf). Actual entity types and valid combinations will be instantiated using Milestone 02 findings.

For relation $r$, let $\mathcal X_r$ denote its event-attribute space:

```math
x_i\in\mathcal X_{r_i}.
```

The two relations need not share attribute dimensions or meanings. Define a relation-specific preprocessing map into a common feature space:

```math
P_r:\mathcal X_r\rightarrow\mathbb R^{d_x},
\qquad
\widetilde x_i=P_{r_i}(x_i).
```

Any data-dependent preprocessing parameters must be fitted on training material only. Missing attributes must be represented explicitly rather than silently interpreted as observed zeros.

If node attributes are used, denote them by:

```math
a_v(t)\in\mathcal A_{\tau(v)}.
```

Only versions available at scoring time may be used. Node identifiers establish entity correspondence and are distinct from descriptive attributes.

The relations $A$ and $B$ must describe distinct, meaningful interaction semantics. Adding reverse edges does not by itself establish the second activity stream required by the hypothesis.

## 3. Normality assumptions

Let an event's underlying anomaly status be:

```math
Y_i=
\begin{cases}
0,&\text{benign},\\
1,&\text{anomalous}.
\end{cases}
```

This status may be unknown. Record available evaluation annotations separately:

```math
\ell_i\in\{0,1,\bot\},
```

where $\bot$ means unknown or unlabeled. An unlabeled event is not automatically benign. Annotation coverage and reliability must be assessed in Milestone 02.

Allow the observed training distribution to contain contamination. Conceptually:

```math
P_{\mathrm{train}}
=
(1-\varepsilon)P_{\mathrm{benign}}
+
\varepsilon P_{\mathrm{anomalous}},
\qquad 0\leq\varepsilon\leq1.
```

The contamination proportion $\varepsilon$ is unknown. This is a conceptual description of the training population, not an assumption that these distributions or their mixture weight can be recovered from the available data. It does not assume that events are independent or that activity is stationary.

The working learning assumption is that training observations retain sufficient recurring benign structure for compatibility learning to support useful ranking. Contamination and changes in activity may weaken this assumption.

Artificial event or history mismatches receive contrast labels, not verified attack labels. Their construction does not establish $Y_i=1$.

A population condition motivating cross-relation information is:

```math
Y\not\!\perp\!\!\!\perp H_{\mathrm{other}}
\mid E,H_{\mathrm{same}}.
```

Here $E$ denotes a random current event, $Y$ its underlying anomaly status, and the two histories its preceding contexts. The condition means that other-relation history contains information about anomaly status beyond the current event and same-relation history.

This is a motivation to investigate, not an established property of the selected data or a prerequisite we can necessarily verify with available labels. Even if it holds, it does not establish that the proposed objective improves on a reference already receiving both histories. That incremental benefit remains the experimental question.

The possibility of anomalous observed history is discussed in [Learning-Based Link Anomaly Detection, §4.1](https://arxiv.org/pdf/2405.18050v2). The [AIT-ADS review](01-1-Paper-Review.md#ait-ads) further motivates checking label coverage and avoiding an automatic assumption of clean initial activity.

## 4. Relations receiving scores

**Proposed default: score both relation types**, subject to Milestone 02 feasibility findings and team review.

Define:

```math
\mathcal R_{\mathrm{score}}=\{A,B\}.
```

For a held-out evaluation interval $I_{\mathrm{test}}$, define the scoring population:

```math
\mathcal E_{\mathrm{score}}
=
\left\{
e_i:
t_i\in I_{\mathrm{test}},
\ r_i\in\mathcal R_{\mathrm{score}},
\ e_i\text{ satisfies documented input requirements}
\right\}.
```

Define each relation's usable labeled evaluation subset:

```math
\mathcal E_{\mathrm{eval}}^{r}
=
\left\{
e_i\in\mathcal E_{\mathrm{score}}:
r_i=r,\ \ell_i\neq\bot
\right\}.
```

Evaluate each relation separately and report annotation coverage. Results on labeled subsets may not represent all scored events if labels are selectively available.

A relation can receive scores even when its labels are insufficient to establish detection quality.

If Milestone 02 establishes that only one relation supports the intended task, revise the target set to $\{A\}$ or $\{B\}$ before model selection, recording the reason. The other relation remains historical context.

For every selected target relation, the proposed model and its reference receive identical eligible inputs:

```math
\mathcal I_i^{\mathrm{cross}}
=
\mathcal I_i^{\mathrm{reference}}
=
\left(e_i,H_{i,\mathrm{same}},H_{i,\mathrm{other}}\right).
```

This preserves the research question: whether the explicit cross-relation training objective adds detection value beyond access to the same typed history.

## Pending Milestone 02

- Dataset and entity mappings.
- Semantic definitions of relations $A$ and $B$.
- Node types and valid schema combinations.
- Available attributes, missingness and availability timing.
- Annotation meaning, reliability and coverage.
- Confirmation of whether one or both relations receive scores.

## Review status

Pending team review. The mathematical notation and proposed scoring scope are study-design choices. Supporting papers motivate the formulation; they do not establish the effectiveness or novelty of the proposed cross-relation objective.

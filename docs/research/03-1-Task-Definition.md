# Issue 3.1 — Scored events, graph types, attributes and normality assumptions

**Status:** Proposed mathematical definition; pending team review.  
**Updated:** 25 October 2026.

Based on the approved [main hypothesis](01-2-Main-Hypothesis.md) and [paper review](01-1-Paper-Review.md). Dataset-specific mappings remain pending [Milestone 02](../../Plan/Milestones/02-Data-Feasibility.md).

## 1. Scored events

Following [Learning-Based Link Anomaly Detection, §2](../../Related%20Papers/Learning%20Based%20Link%20Anomaly%20Detection.pdf) and the typed-event formulation in [Reha et al., §3](../../Related%20Papers/AD%20on%20Heterogenous%20TG.pdf), represent the observed graph as a chronological sequence:

```math
\mathcal E=(e_1,\ldots,e_N),
\qquad
t_1\leq\cdots\leq t_N.
```

Each observation is an event:

```math
e_i=(u_i,v_i,r_i,t_i,x_i),
\qquad
r_i\in\mathcal R=\{A,B\}.
```

| Symbol | Meaning |
|---|---|
| $u_i$ | Source entity identifier |
| $v_i$ | Destination entity identifier |
| $r_i$ | Observed relation type |
| $t_i$ | Event timestamp |
| $x_i$ | Current-event attributes available at scoring time |

Repeated interactions between the same endpoints remain separate observations indexed by $i$.

### Eligible preceding history

Define the indices of eligible preceding events:

```math
J_i=\{j\mid t_j\lt t_i,\ e_j\text{ is available under the history policy}\}.
```

Partition those indices by relation:

```math
J_{i,\mathrm{same}}=\{j\in J_i\mid r_j=r_i\}.
```

```math
J_{i,\mathrm{other}}=\{j\in J_i\mid r_j\neq r_i\}.
```

The corresponding histories are subsequences in chronological order:

```math
H_{i,\mathrm{same}}=(e_j)_{j\in J_{i,\mathrm{same}}}.
```

```math
H_{i,\mathrm{other}}=(e_j)_{j\in J_{i,\mathrm{other}}}.
```

Both histories retain repeated observations. Section 3.2 will specify availability, equal timestamps, initialization and state updates.

Historical memory or sampled neighborhoods may summarize these histories. The notation does not require the model to retain every past event.

### Event-level anomaly score

Assign one score to each eligible observed event:

```math
s_i=S_\theta(e_i\mid H_{i,\mathrm{same}},H_{i,\mathrm{other}}).
```

A larger score indicates greater suspected abnormality. Ground-truth anomaly labels are excluded from scoring inputs.

As an initial scoring convention, follow [Learning-Based Link Anomaly Detection, §5.1](../../Related%20Papers/Learning%20Based%20Link%20Anomaly%20Detection.pdf):

```math
s_i=1-p_\theta(e_i\mid H_{i,\mathrm{same}},H_{i,\mathrm{other}}),
\qquad
p_\theta\in(0,1).
```

Here $p_\theta$ is a learned compatibility output. It is not assumed to be a calibrated probability of benignness.

The exact encoder, prediction head and training objective are separate model-design choices. This section defines the event-level task and score direction.

## 2. Graph types and attributes

### Node types

Let $\mathcal V$ be the entity set and $\mathcal T$ the node-type set. Define:

```math
\tau:\mathcal V\rightarrow\mathcal T.
```

The mapping assigns each entity its node type.

### Relation schema

Let $\mathcal C$ specify permitted source-type, relation and destination-type combinations:

```math
\mathcal C\subseteq\mathcal T\times\mathcal R\times\mathcal T.
```

Every modeled event must satisfy:

```math
(\tau(u_i),r_i,\tau(v_i))\in\mathcal C.
```

This schema is our formalization of the typed-event setting motivated by [Reha et al.](../../Related%20Papers/AD%20on%20Heterogenous%20TG.pdf).

Milestone 02 must establish the actual entity types, relation meanings and permitted combinations.

Relations $A$ and $B$ must represent distinct, meaningful interactions. Adding a reverse edge does not by itself establish a second activity stream for the hypothesis.

### Event attributes

For each relation $r$, define an attribute space $\mathcal X_r$:

```math
x_i\in\mathcal X_{r_i}.
```

Relations may have different feature dimensions and meanings. Define a preprocessing map into a common feature space:

```math
P_r:\mathcal X_r\rightarrow\mathbb R^{d_x}.
```

```math
\widetilde x_i=P_{r_i}(x_i).
```

This mapping is a proposed representation choice. Any data-dependent preprocessing parameters must be fitted on training material only.

Represent missing attributes explicitly rather than silently treating them as observed zeros.

### Optional node attributes

If node attributes are used, write:

```math
a_v(t)\in\mathcal A_{\tau(v)}.
```

Only attribute versions available at scoring time may be used. Entity identifiers establish correspondence across events; they are distinct from descriptive attributes.

## 3. Normality assumptions

### Underlying status and available labels

Let the underlying anomaly status of an event be:

```math
Y_i=
\begin{cases}
0,&\text{benign},\\
1,&\text{anomalous}.
\end{cases}
```

Available annotations are recorded separately:

```math
\ell_i\in\{0,1,\bot\}.
```

Here $\bot$ means unknown or unlabeled. An unlabeled event is not automatically benign.

Milestone 02 must establish what labels mean, how they were obtained, their coverage and their limitations.

### Contaminated observed training activity

Allow the observed training population to contain benign and anomalous events:

```math
P_{\mathrm{train}}
=
(1-\varepsilon)P_{\mathrm{benign}}
+
\varepsilon P_{\mathrm{anomalous}},
\qquad
0\leq\varepsilon\leq1.
```

The contamination proportion $\varepsilon$ is unknown. This expression describes a conceptual mixture; it does not claim that its components or mixture weight can be recovered.

It also does not assume independent events or stationary activity.

The working assumption is that observed training activity retains sufficient recurring benign structure for compatibility learning to support useful anomaly ranking. Contamination and changes in behavior may weaken this assumption.

[Learning-Based Link Anomaly Detection, §4.1](../../Related%20Papers/Learning%20Based%20Link%20Anomaly%20Detection.pdf) discusses anomalous observations entering historical context.

The [AIT-ADS paper](../../Related%20Papers/Introducing%20a%20New%20Alert%20Data%20Set%20for%20Multi-Step%20Attack%20Analysis.pdf) and its [review notes](01-1-Paper-Review.md#ait-ads) further motivate checking annotation coverage and avoiding an automatic assumption of clean initial activity.

### Artificial contrasts

Artificial event or history mismatches receive training contrast labels. These are distinct from ground-truth anomaly labels.

Generating a mismatch does not establish:

```math
Y_i=1.
```

Observed pairings may contain anomalies, and artificial mismatches may resemble legitimate activity. Their usefulness must be established through held-out evaluation on observed events.

### Cross-relation information

A population condition motivating the use of other-relation history is:

```math
Y\not\!\perp\!\!\!\perp H_{\mathrm{other}}
\mid E,H_{\mathrm{same}}.
```

Here $E$ is a random current event, $Y$ its underlying anomaly status, and the histories are its preceding contexts.

The condition means that other-relation history contains anomaly-relevant information beyond the current event and same-relation history.

This is our conceptual motivation, not a result established by the cited papers or the selected dataset. Available labels may not permit a reliable direct test of this condition.

Even when such information exists, the reference model may already exploit it. The research question is whether explicit cross-relation consistency training adds useful detection performance beyond that reference.

## 4. Relations receiving scores

**Proposed default: score both relations**, subject to Milestone 02 feasibility findings and team review.

Define the target relation set:

```math
\mathcal R_{\mathrm{score}}=\{A,B\}.
```

Let $I_{\mathrm{test}}$ be the held-out test interval and let $b_i=1$ indicate that an event satisfies the documented input requirements.

Define the indices of scored test events:

```math
K_{\mathrm{score}}
=
\{i\mid t_i\in I_{\mathrm{test}},\ r_i\in\mathcal R_{\mathrm{score}},\ b_i=1\}.
```

For each relation $r$, define the usable labeled evaluation indices:

```math
K_{\mathrm{eval}}^{r}
=
\{i\in K_{\mathrm{score}}\mid r_i=r,\ \ell_i\neq\bot\}.
```

Report detection results separately by relation, together with label coverage and any excluded events.

Results on labeled subsets may not represent the full scored population when annotation availability is selective.

A relation can receive scores even when its labels are insufficient to establish detection quality.

If Milestone 02 establishes that only one relation supports the intended task, revise the target set to $\{A\}$ or $\{B\}$ before model selection and record the reason. The other relation remains historical context.

### Equal information for the main comparison

For each target event, both models receive the same eligible inputs:

```math
\mathcal I_i^{\mathrm{cross}}
=
\mathcal I_i^{\mathrm{reference}}
=
(e_i,H_{i,\mathrm{same}},H_{i,\mathrm{other}}).
```

The proposed model uses the cross-relation objective; the reference uses $\lambda=0$, as specified in the approved [hypothesis](01-2-Main-Hypothesis.md).

This comparison tests the incremental value of explicit cross-relation consistency training beyond access to the same typed history.

## Pending Milestone 02

- Dataset and entity mappings.
- Definitions of relations $A$ and $B$.
- Node types and valid schema combinations.
- Available attributes, missingness and availability timing.
- Annotation meaning, reliability and coverage.
- Confirmation of whether one or both relations receive scores.
- Documented input requirements and exclusion reporting.

## Team review

Pending. Supporting papers motivate the event formulation and scoring convention. The schema notation, normality assumptions and scoring scope are proposed study-design choices; they do not establish the effectiveness or novelty of the cross-relation objective.

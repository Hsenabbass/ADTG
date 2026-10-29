# 03.2 — Supervision, Comparisons, and Evaluation Protocol
**Status:** Complete | **Updated:** 27 October 2026

**Goal:** Define the self-supervised training objectives, select baselines to isolate the value of cross-relation learning, and set the operational evaluation metrics.

**Based on:** Findings from [Research Foundations and Contribution](../../Plan/Milestones/01-Research-Foundations.md) and [Data and Resource Feasibility](../../Plan/Milestones/02-Data-Feasibility.md), and the dataset scope defined in [Task and Splits](03-1-Task-and-Splits.md).

---

## 1. Self-Supervised Training Objectives
Because real-world cybersecurity datasets possess a massive class imbalance (where anomalies are extremely rare), the model must be trained in a self-supervised manner using generated contrasts on benign traffic. The training loss relies on two primary objectives:

*   **Same-Relation Link Contrast (L_event):** This is the baseline graph objective. It teaches the model the foundational **structural, temporal, and contextual** rules of the network by introducing artificial perturbations to a single data stream.
    *   *Structural/Contextual Example:* The model observes User A connect to PC-1 at 9:00 AM transferring 5MB. We train the model by holding the user and time intact, but swapping the destination to PC-99 (Structural Anomaly), or artificially inflating the transfer size to 50GB (Contextual Anomaly). The model learns to score the observed connection as normal and the synthetic perturbations as anomalous.
*   **Cross-Relation Context Mismatch (L_cross):** This is the proposed architectural novelty. We hold the target event (e.g., a network alert) and its same-relation context fixed, but artificially swap the *other-relation* history (e.g., authentication history) with a mismatched history drawn from a different, volume-matched host.
    *   *Cross-Relation Example:* PC-1 generates a high-volume data transfer alert. The model checks PC-1's recent history, sees a legitimate administrator logged in 5 minutes ago, and scores the transfer as normal. We then artificially swap PC-1's history with PC-2's history (where no one logged in). The model must learn to flag this logically mismatched pair as highly anomalous.

## 2. Detailed Ablation Control Strategy
To scientifically prove that our cross-relation architecture is responsible for improved anomaly detection, we must implement a strict ablation study. In machine learning, an "ablation" means surgically removing or substituting a single component of a complex model to isolate its exact contribution.

*   **Why we need it:** If our proposed model beats the baseline, reviewers may argue: *"Your model didn't win because cross-relation data is useful. It won because adding a second loss function simply added more mathematical parameters and acted as a generic regularizer."* The ablation control directly neutralizes this critique.
*   **Normal Equation vs. Cross-Relation:**
    *   *Normal Equation:* A standard Temporal Graph Network evaluates an event based entirely on its own historical stream (e.g., evaluating a network packet using only past network packets).
    *   *Cross-Relation Equation:* Evaluates an event by actively bridging two separate streams (e.g., evaluating a network packet using past authentication logs).
*   **The Ablation Mechanism (Same-Relation Corruption Control):**
    To isolate the value of *crossing the streams*, we create a control model that has the exact same mathematical complexity and negative sampling difficulty, but we restrict it to a single data stream. 
    *   *Proposed Approach:* Network Alert + Fake Authentication History.
    *   *Ablation Control:* Network Alert + Fake *Network* History (from a different, volume-matched host).
*   **The Verdict:** If the Proposed Cross-Relation model significantly outperforms the Same-Relation Ablation Control, we have undeniable mathematical proof that the semantic fusion of two different sensors is the true source of the anomaly detection power.

## 3. Distinguishing Label Utility
To prevent data leakage, there is a strict boundary detailing what different types of labels establish in our pipeline:
*   **Synthetic Cross-Relation Mismatch Probes:** These are the artificially generated "fake" anomalies created by `L_event` and `L_cross`. They are used *exclusively* during the training phase. Their only utility is to establish that the model can mathematically learn temporal and cross-sensor dependencies without needing human labels.
*   **Observed CERT Incident Labels:** The actual ground-truth attacks in the dataset. While the neural network remains strictly blind to labels (no labels enter event features, graph memory, or self-supervised loss), the external evaluator script is permitted to use the answer key on the Validation split to calculate metrics for hyperparameter tuning and Early Stopping. Test labels remain strictly isolated for the final evaluation to establish operational, real-world anomaly detection utility.

## 4. Baseline Comparison Matrix
To rigorously isolate the value of cross-relation learning and satisfy the requirement to prove what a graph captures that a flat representation misses, models are evaluated on the exact same chronological splits:

| Model Tier | Methodology | Justification in Protocol |
| :--- | :--- | :--- |
| **EdgeBank** | Memory Heuristic | Tests if simple historical memorization of seen interactions is sufficient. |
| **MIDAS-R** | Streaming Sketch | Tests if simple edge burst/microcluster detection is sufficient without modeling relation semantics. |
| **Isolation Forest** | Flat Tabular ML | A strict non-graph baseline using engineered flat features (e.g., explicit cross-relation rolling counts and time-deltas). Proves that relational message-passing graphs capture information that flat tabular arrays miss. Must include explicit cross-relation rolling counts, time_elapsed ($\Delta t$), role, and department. |
| **Reference CTDG (lambda = 0)** | Vanilla Temporal Graph | A model trained only with `L_event`. Serves as the direct architectural control to isolate the value of cross-sensor fusion. |
| **Proposed CTDG (lambda > 0)** | Cross-Relation Graph | The proposed architecture utilizing both `L_event` and `L_cross`. |

## 5. Primary Metrics Selection
Prior literature uses a highly fragmented mix of metrics: MIDAS and GADY evaluate using AUROC and AP; AGDiff uses F1-Scores; FusionITD focuses on True Positive Rates (TPR) and False Positive Rates (FPR); and ExpGraph uses Fidelity. 

However, under extreme class imbalance (where >99% of the data is normal background noise), metrics like standard AUROC, F1, and TPR/FPR can be deeply deceptive. They artificially inflate performance by heavily rewarding the model for easily identifying abundant normal data. 
*   **Primary Threshold-Free Metric:** We select **Average Precision (AP)** as our primary metric because it comprehensively evaluates precision across all recall levels and heavily penalizes false positives at the very top of the ranking.
*   **Supporting Context:** AUROC is tracked and reported solely as supporting context to align with legacy literature, but will never be used as the primary claim for model superiority.
*   **Is AP and AUROC enough?** No. While AP and AUROC successfully evaluate the mathematical ranking of the model, they do not answer the practical question of how many alerts a human can physically review in a day. Therefore, they must be paired with operational triage constraints.

## 6. Operational Triage Constraints
To bridge the gap between academic metrics and real-world utility, we evaluate the model under the strict constraints of a Security Operations Center (SOC). A highly accurate model is useless if it is too slow to keep up with live network traffic or requires a supercomputer to run.

*   **Bounded Investigation Capacity (Precision@K and Recall@K):** We simulate a human analyst who has a fixed daily budget to review alerts rather than relying on theoretical mathematical thresholds. We sort the anomaly scores in descending order and slice the top $K$ alerts per day (e.g., $K = 50$). The core evaluation isolates what fraction of those top $K$ alerts are actual attacks (**Precision@K**) and how much of the total attack campaign was caught within that budget (**Recall@K**).
*   **Computational Tracking (Deployability):** To prove the model is viable for live streaming deployment, every benchmark run must explicitly log three physical resource limits:
    *   **Wall-Clock Training Time (sec/epoch):** Measures how long the model takes to learn from the data. If the proposed graph model takes weeks to train compared to minutes for the baselines, this operational penalty must be strictly documented.
    *   **Inference Latency (ms/1k events):** Measures how fast the model scores new, incoming events (throughput). It must be fast enough to process high-volume network traffic in real-time without creating a backlog.
    *   **Peak Memory Consumption (RAM/VRAM in MB):** Measures the maximum amount of computer memory required during execution. Graph neural networks are notoriously memory-intensive, and we must prove the model will not trigger an "Out of Memory" crash on a standard deployment server.

## 7. Budget Parity & Stability Validation
To ensure a fair fight against the baselines and prevent biased hyperparameter tuning:
*   **Budget Parity:** All baseline models and the proposed architecture will receive the exact same hyperparameter tuning budgets. We will not arbitrarily handicap simpler models.
*   **Stability Validation:** To prove that performance gains are statistically stable and not the result of a lucky initialization, all neural network results will be averaged across **3 random seeds**. Furthermore, we will utilize block-bootstrap temporal confidence intervals on the test stream to account for chronological dependence.

---

### Issue 3.2 completion record

* [x] Protocol settled: Self-supervised objectives, baselines, operational constraints, and evaluation metrics defined in full (27 October 2026).
* [x] Team review completed; the evaluation protocol was approved as written, as reported by Zahweh on 27 October 2026.
* [x] Record the review outcome, reporting date, corrections and remaining limitations below.

Running experiments is later work, not a condition for closing this evaluation protocol. Designing the test constraints and successfully executing them are different things. We should not claim to have proven the value of cross-relation learning based solely on this design document.

**Reviewer:** Project team (individual names not recorded) | **Approval reported:** 27 October 2026

**Corrections / open concerns:** No corrections requested. Existing evaluation limits and baseline parameters remain documented for later reuse. Approval completes issue 3.2; it does not execute the pipeline or definitively select hyperparameter values. The approved issue 3.1 establishes the strict chronological data splits for further study.
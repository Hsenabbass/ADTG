# 5.7 — Runtime optimization

**Disposition (26 November 2026):** The owner removed 5.7 from the active M5 scope. The runtime review supports handing off the current CPU implementation. [5.6 pilot measurements](05-6-Pilots-and-M6-Handoff.md#pilot-results) · [proposed model design](05-1-Design-and-Development-Contract.md)

## Runtime assessment

The matched 10K mechanics run took 2.89 seconds of training on CPU and 11.17 seconds on Apple GPU. The 20-pass one-hop diagnostics took 55.69, 275.15 and 549.97 seconds of training for 10,000, 50,001 and 100,000 targets, respectively. All diagnostics ran on Mac CPU. Each scored four checkpoints on the same 1,000-event validation sample. The timing table records setup and sample-validation costs separately. [One-hop timing](../evaluation/06-1-Comparison-Readiness.md#one-hop-timing) · [CPU and GPU pilot](05-6-Pilots-and-M6-Handoff.md#pilot-results)

M6 measures the complete validation workload to budget the comparisons. Each validation check currently restores a checkpoint and rebuilds its history index. If replay threatens that budget, the first candidate is to reuse the weight-independent index and reset the replay cursor for each checkpoint. Any M6 speedup must preserve causal replay, the scored event IDs and scores within the declared tolerance before the evaluation freeze. M7 can consider larger changes after reviewing the measured costs. [6.1 preflight](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) · [M7 extension plan](../../Plan/Milestones/07-Analysis-and-Extensions.md)

# M1 — Competitor reproduction and R hypothesis

Active. MIDAS-R, Isolation Forest, GraphMixer, DyGFormer, and ADTG TGN completed development runs on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. The three graph encoders have matched R-off and R-on fits. GraphMixer and DyGFormer use the strict swap policy for R-on. Native reproduction and review are pending. [M1 report](../../docs/milestones/01-Competitor-Reproduction.md) · [CERT results](../../docs/milestones/01-Competitor-Reproduction.md#cert-results) · [SPEDIA results](../../docs/milestones/01-Competitor-Reproduction.md#spedia-results) · [THEIA results](../../docs/milestones/01-Competitor-Reproduction.md#theia-results) · [ATLAS results](../../docs/milestones/01-Competitor-Reproduction.md#atlasv2-edr-results) · [Research plan](../README.md)

## Work and acceptance

1. Select a small set of public implementations with distinct strengths. Pin each revision and reproduce a declared result in its native protocol.
2. Register the shared comparison protocol and the criterion for beating the competition before inspecting common-task competitor scores.
3. Adapt eligible methods to the shared event-ranking task. Run matched R-on and R-off pairs where the architecture supports them. Compare relation-level behavior, cases found and missed, reproduction gaps, and costs.

M1 hands M2 a reproducible shortlist, development evidence about the R hypothesis, and a ranked list of model failures worth investigating. The project owner reviews the evidence before accepting the handoff.

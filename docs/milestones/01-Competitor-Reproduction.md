# M1 — Competitor reproduction and R hypothesis

Updated December 2, 2026. Ready to start. This milestone turns the completed reading into runnable competitors and tests whether explicit cross-relation learning helps across model families. Begin with reproduction, then use the shared event-ranking protocol to compare the models. [Execution plan](../../Plan/Milestones/01-Competitor-Reproduction.md) · [Reading library](../../Reading%20Library/README.md)

## Reproduce the shortlisted methods

Use the papers already reviewed to select a small set with different modeling strengths. Screen for relevance to observed-event anomaly ranking, public code and license, usable data, and available compute. Record the source, revision, dependencies, released weights if available, native split, score metric, and settings. Run a declared reference experiment in the authors' protocol and report the measured result and any reproduction gap. For the shared CERT comparison, fit on the common training population under a declared supervision policy. Label any method whose allowed inputs or objective make a direct comparison unsuitable.

## Compare on the shared task

Freeze the comparison contract and the criterion for outperforming competitors before viewing their common-task scores. Specify the observed target events, chronological populations, admissible evidence, score deadline, training and tuning allowance, tie-breaking, metrics, and primary improvement criterion. Use case recall at the shared 50-alert daily budget as the operational headline. Include event precision and recall, pooled average precision, per-relation results, and cost. Record the proposed held-forward protocol and any data exposure that affects its use. [Current evaluation contract](../Three-Relation-Study.md#evaluation)

For each compatible model, fit R-on and R-off with identical typed evidence, architecture, ordinary objective and examples, seed, training schedule, and score procedure. R-on adds an objective that distinguishes genuine other-relation history from a matched replacement. Both arms score genuine evidence. If the backbone needs an adapter, share it across the two versions. A model can remain a competitor when a meaningful matched R intervention is unavailable. Treat comparisons that vary access to other-relation history as evidence about input availability. The matched R pair measures the effect of adding the objective.

## Evidence and handoff

The current [CERT development comparison](../Three-Relation-Study.md#validation-results) supplies an initial reference and shows that R-on gains concentrate in file hits. M1 will record native reproduction outcomes, shared-task development results, case overlap, relation-specific failures, and runtime. For each R pair, record the matching checks, number of eligible replacements, and cases gained or lost. Exact settings, commands, and artifact references belong here as work proceeds. New runs and independent review are pending. M2 receives the list of failures and complementary strengths. M4 receives the reproducible matched pairs and the comparison protocol.

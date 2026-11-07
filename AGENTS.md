# Repository instructions

Read `Plan/README.md` and the active milestone plan before changing project work. Preserve approved protocol decisions; M4 and later work follows `docs/milestones/03-Study-Design.md`.

For milestone documentation, follow [the documentation standard](docs/DOCUMENTATION.md). Every milestone needs detailed issue files and one plain-language milestone report outside `Plan/`. Keep both current as work progresses, link them from the plan and documentation index, and distinguish verified implementation from independent review and acceptance. Do not mark a milestone complete merely because its report exists.

Apply this format automatically to every milestone. M1–M4 have main team reports linked in `docs/README.md`. Keep every main milestone report in `docs/milestones/`, including M3; do not create duplicate reports elsewhere. Keep one detailed report per issue; fold related source/code notes into that report rather than creating parallel prose files.

Mathematical rigor is a project-wide requirement, including task/model definitions, algorithm correctness, probability/statistics and taxonomy logic. Follow the mathematical specification and evidence requirements in `docs/DOCUMENTATION.md`. State assumptions, specify core procedures in pseudocode, and develop derivations/proofs alongside design and implementation. Distinguish proved conditional claims, applicable cited results, implementation checks, empirical findings and unresolved hypotheses. Keep arguments with the relevant issue record; 5.5 coordinates review from 5.1 onward. Preserve M3's approved decisions and M4's completion; stronger documentation does not establish new guarantees or reopen milestones.

Before documentation commits, run `python3 tools/check_docs.py --self-test`. Follow the required formula checks in `docs/DOCUMENTATION.md`; local MathJax success is insufficient. Use `\mathrm` rather than `\operatorname`, escape pipes in tables, and verify changed equations visually on GitHub before reporting publication complete.

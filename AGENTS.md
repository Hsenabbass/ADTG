# ADTG documentation rules

Apply these rules whenever you create or edit project text in this directory. This includes README files, research notes, protocols, experiment reports, figure captions, and instructions. Follow any explicit format or editing direction the user gives for the task.

## Format and organization

- Write project documentation in Markdown (`.md`). The main prospectus uses LaTeX. Use LaTeX for another document only when the user explicitly requests it. Existing source papers and figures may retain their original formats.
- Give each topic one authoritative home. Update that file in place and link to it from elsewhere. Keep the root README as the entry point and use folder READMEs only when they help someone navigate, build, or reproduce work.
- Add a file or folder when it serves a distinct purpose or when separating it makes the material easier to find, read, or maintain. Keep closely related material together. Group items by purpose and avoid nesting folders that contain a single item without a clear reason.
- Use stable, descriptive filenames and relative links within the repository. Record a decision and its rationale where the decision is used. Keep older versions in Git history when practical.

## Structure and language

- Lead with the purpose and the main point or current status. Put background and supporting detail where the reader needs them.
- Use one title and meaningful headings in order. Put one idea in each paragraph. Use numbered lists for ordered steps, bullets for short sets, tables for comparisons, and diagrams when relationships are easier to see than describe.
- Use plain, direct language and active voice. Define unfamiliar terms and abbreviations on first use. Keep one term for each concept throughout the project. Keep exact technical details when they affect interpretation or reproduction.
- Cut repetition, filler, and process narration. Include an example when it makes an ambiguous definition or procedure concrete. Move bulky logs and raw outputs into linked artifacts when readers need them.

## Research records

- For current milestone work, read the [research plan](Plan/README.md) and the relevant execution plan. Follow the [milestone documentation standard](https://github.com/Hsenabbass/ADTG/blob/8a47dd4c251161e695247ebab30047881fc96395/docs/DOCUMENTATION.md) for issue records and main reports.
- Preserve the [approved M3 protocol](https://github.com/Hsenabbass/ADTG/blob/8a47dd4c251161e695247ebab30047881fc96395/docs/milestones/03-Study-Design.md) and acceptance decisions when working on the earlier study. Its [archived plan](https://github.com/Hsenabbass/ADTG/blob/8a47dd4c251161e695247ebab30047881fc96395/Plan/README.md) records that study's milestones and settings.
- Distinguish a question, a candidate, an accepted decision, and an observed result. State assumptions, scope, and unresolved limitations wherever they affect the claim.
- Cite the primary source for external claims when available. Link internal claims to the relevant decision, protocol, or evidence. Keep citations near the claims they support.
- For experiments, record the question, evaluated population, compared methods, relevant settings, metrics with denominators, and the result. Link run evidence and reproduction commands where useful. Use only the detail the reader needs to interpret or verify the result.
- Keep raw CERT identifiers, answer keys, and per-event evidence in ignored local storage.
- Define notation before using it. Where a formula drives a decision, explain what it measures and give a small example if the interpretation is unclear.

## Editing and final checks

- Read the relevant text and nearby guidance before editing. Preserve meaning, decisions, evidence, and uncertainty in a wording-only pass. Update affected summaries and links when a substantive decision changes.
- Verify facts, figures, terminology, links, and any commands touched by the edit. Check heading order, table rendering, and figure captions in the intended format.
- Run `python3 tools/check_docs.py --self-test` before committing documentation. Use fenced `math` blocks, GitHub's dollar-plus-backtick syntax for Markdown-sensitive inline math, and `\mathrm` for named functions. Use `\lt` for less-than comparisons and escape literal table pipes. Visually check changed equations on GitHub after publishing.
- Read the finished document from the beginning. A new reader should quickly understand what the document is for, what the key point is, and where to find supporting detail.

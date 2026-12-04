# Heterogeneous Anomaly Detection on Temporal Graphs

The [prospectus](paper.pdf) records the original research proposal. Sections 1–2 define the problem and related work, Sections 3–4 describe the proposed system and CERT study, and Sections 5–6 give the open comparisons and roadmap. Read the [current project walkthrough](../docs/Research-Walkthrough.md) for the final detector and observed benchmark results.

- [Editable LaTeX manuscript](paper.tex) and [BibTeX references](references.bib)
- [Five editable TikZ figures](figures/)
- [Reading library](../Reading%20Library/README.md)
- [CERT data and local storage](../benchmarks/README.md#obtain-the-frozen-inputs)

Build from this directory with TeX Live, including TikZ, BibTeX and the packages listed in the manuscript.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper.tex
```

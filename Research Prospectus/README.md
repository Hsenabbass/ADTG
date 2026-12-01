# Heterogeneous Anomaly Detection on Temporal Graphs

Start with [the prospectus](paper.pdf). Sections 1–2 define the problem and related work, Sections 3–4 describe the candidate system and the CERT study, and Sections 5–6 give the open comparisons and roadmap.

- [Editable LaTeX manuscript](paper.tex) and [BibTeX references](references.bib)
- [Five editable TikZ figures](figures/)
- [Reading library](../Reading%20Library/README.md)
- [CERT data and storage](../README.md#local-storage)
- [Earlier repository reading notes](notes/repository-review.md), retained as background

Build from this directory with TeX Live, including TikZ, BibTeX and the packages listed in the manuscript.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper.tex
```

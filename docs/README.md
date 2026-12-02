# ADTG research records

The current CERT r5.2 comparison trains and validates on observed file, logon, and device events. The default review budget is 50 alerts per day across the three relations. The report also records results at 25 and 100 alerts per day on the same split. [Three-relation comparison](Three-Relation-Study.md#validation-results)

| Experiment | Training objective |
| --- | --- |
| Isolation Forest | Fit random isolation trees to observed event features without labels. |
| R-off TGN | Distinguish genuine events from endpoint or mark substitutions. |
| R-on TGN | Use the R-off objective and learn to detect replacements of other-relation history. |

The [research prospectus](../Research%20Prospectus/paper.pdf) gives the research question and roadmap. The [reading library](../Reading%20Library/README.md) indexes the source papers.

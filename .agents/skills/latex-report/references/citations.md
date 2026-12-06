# Stable mapped citations

Read `Fine-Tuning-Report/projreport.bib` and `Fine-Tuning-Report/projreport.tex` before adding or editing citations.

Preserve existing keys (e.g., `araci2019finbertfinancialsentimentanalysis`, `devlin2019bertpretrainingdeepbidirectional`, `wu2023bloomberggptlargelanguagemodel`). Add verified new entries to `Fine-Tuning-Report/projreport.bib`, not a new `refs.bib`; preserve `\bibliographystyle{ACM-Reference-Format}` and `\bibliography{projreport}` in `projreport.tex`. Ensure required template citations such as `ACMCODE` are resolved in `projreport.bib` before final submission (and remove the template's sample guidance section with `bowman:reasoning` / `dormann:API` before submission).

For a new or disputed entry, inspect DOI/arXiv/publisher/author-institution metadata and the actual paper for the cited claim. A citation from memory is not verification. Record identifier, metadata source, and relevant section/page.

If a claim or citation cannot be verified, record the unresolved issue or qualify/remove the claim within the user's scope. Do not invent fields or insert `PLACEHOLDER_` keys into a finished manuscript. Keep math, reference commands, and bibliography keys intact during style passes.

The verification script checks only the active manuscript and declared bibliographies. It cannot establish that a paper exists or supports a scientific claim; the source-level citation check, BibTeX build, and human source inspection complement one another.

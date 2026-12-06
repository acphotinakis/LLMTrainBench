# Existing acmart report and build

Read `Fine-Tuning-Report/LAYOUT.md` and `Fine-Tuning-Report/projreport.tex` first. Preserve:

```latex
\documentclass[sigconf]{acmart}
\bibliographystyle{ACM-Reference-Format}
\bibliography{projreport}
```

The report uses two-column `acmart` formatting with `sigconf`, RIT affiliation, and four separate `\author` / `\affiliation` / `\email` blocks (`Andrew Maust`, `Andrew Photinakis`, `Maggie Birmingham`, `Joe Hess`). Preserve existing section labels (`motivation`, `related work`, `design`, `analysis`, `legal considerations`, `ethical considerations`, `conclusions`) and `% LAYOUT.md Mapping:` guidance comments. Do not switch to `IEEEtran`, `biblatex`, Biber, or chapter-based classes.

Tables keep captions/labels above tabular material; figures keep captions/labels below. Use `figure*` / `table*` for full-width floats spanning both columns. Inspect compiled pages before changing float sizes or placement. Do not squeeze margins, fonts, or line spacing to meet a page target.

From the `Fine-Tuning-Report/` directory (or via `verify_paper.py --build`):

```sh
cd Fine-Tuning-Report && latexmk -pdf -interaction=nonstopmode projreport.tex
```

Verify the subprocess exit status and these outputs in `Fine-Tuning-Report/`:

- `Fine-Tuning-Report/projreport.pdf`
- `Fine-Tuning-Report/projreport.log`
- `Fine-Tuning-Report/projreport.blg` and `Fine-Tuning-Report/projreport.bbl`

A failed build cannot be rescued by a PDF left over from an earlier build. Undefined citations/references, TeX/BibTeX errors, and stale output block acceptance. Overfull/underfull boxes require visual inspection of the affected pages, not automatic global format changes. Before final submission, delete the template's `\section{Addditional Guidance - Delete This Section Before Any Submission}` block.

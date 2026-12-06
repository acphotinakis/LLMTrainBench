# Existing IEEEtran report and build

Read `deliverables/report/AGENTS.md` and `main.tex` first. Preserve:

```latex
\documentclass[conference, letterpaper]{IEEEtran}
\bibliographystyle{IEEEtran}
\bibliography{IEEEabrv,research-library}
```

The report has two columns and sections, not KOMA/report chapters. Preserve
RIT capstone metadata, both authors, the term 2261 header/footer, and existing
section inputs. Do not add `geometry`, `titlesec`, `biblatex`, Biber, thesis
frontmatter, declarations, or chapter-page patches. Use `IEEEtran.cls` and
`IEEEtran.bst` already present. Numeric references use existing `\cite{Key}`.

Tables keep captions/labels above tabular material. Figures/tables use the
report's top-placement conventions (`[!t]`); use the appropriate starred float
for genuinely full-width material. Inspect the compiled pages before changing
float sizes or placement. Do not squeeze margins, fonts, or line spacing to
meet a page target. Regenerate figures from identified source data only when
that generation is within the task; do not invent a CSV or hand-change numbers.

From the workspace:

```sh
make -C deliverables/report
```

The Makefile always invokes latexmk so changes to included sections,
bibliographies, and local class/style files are checked. It uses local TeX
Live/MacTeX (`/Library/TeX/texbin`), pdflatex, and BibTeX; Windows `py -3.13`,
PowerShell, Biber, or a new build script are not needed. Verify the subprocess
exit status and these outputs:

- `deliverables/report/build/main/main.pdf`
- `deliverables/report/build/main/main.log`
- `deliverables/report/build/main/main.blg` and `main.bbl`

A failed build cannot be rescued by a PDF left over from an earlier build.
Undefined citations/references, TeX/BibTeX errors, and stale output block
acceptance. Overfull/underfull boxes require visual inspection of the affected
pages, not automatic global format changes. Do not clean the whole build tree
by default; diagnostics are useful, and a routine edit needs no destructive
cleanup. PDF inspection tools depend on the host; report if preview is unavailable.

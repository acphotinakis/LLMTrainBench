---
name: latex-report
description: Draft, revise, cite, and verify the llm_flow acmart capstone report in Fine-Tuning-Report/ using LAYOUT.md, projreport.bib, and project evidence. Use for report prose, citation, layout, or build work; not to scaffold a new thesis or rerun training/evaluation experiments.
metadata:
  upstream: witold-andelie/claude-latex-paper-skill
  upstream-revision: 88e82d660d2201fe4bb2eb27959dbdbf4ff8437c
---

# LLM Flow LaTeX Report

Work on the existing report in `Fine-Tuning-Report/`, preserving its `acmart` format, course template structure, and scientific accuracy.
Resolve project paths from the `llm_flow` workspace root (`/Users/acphotinakis/Documents/Fall2026/MGIS489/project/llm_flow/`), not from the installed skill directory.

## Required context

Read workspace `AGENTS.md` and these existing report files before drafting:

- `Fine-Tuning-Report/LAYOUT.md`: project-tailored section breakdown and writing prompts.
- `Fine-Tuning-Report/projreport.tex`: active `acmart` manuscript, authors, and mapped section comments.
- `Fine-Tuning-Report/projreport.bib`: current BibTeX entries and citation keys.

Consult only the changed section's raw evidence next (configs, code, docs, or saved results); do not load unrelated files. Existing authors (`Andrew Maust`, `Andrew Photinakis`, `Maggie Birmingham`, `Joe Hess`), RIT affiliation, `acmart` document class, and section structure are already established. Do not scaffold a different document class (`IEEEtran`, `report`, `book`) or a separate `refs.bib`.

## Task and role

- **Implementer**: apply authorized report changes inside `Fine-Tuning-Report/`. Preserve unrelated edits, `% LAYOUT.md Mapping:` comments, and exact data/keys/math.
- **Reviewer**: inspect prose, sources, citations, and layout; return findings without altering evidence.
- **Verifier**: run authorized checks/builds and record results.

Existing authorization for an edit is sufficient. Do not commit, publish, delete evidence, or run new training/evaluation experiments unless requested. If measured results are missing, report the limitation or frame around the research question rather than inventing values.

## Work and verification

1. Inspect `Fine-Tuning-Report/projreport.tex` and identify the requested section. Use [evidence-map.md](references/evidence-map.md) for claims, [citations.md](references/citations.md) for citation work, [style.md](references/style.md) for prose, or [latex.md](references/latex.md) for layout/build work. Read only the applicable reference.
2. Make the authorized change. Keep implemented/configured details distinct from measured results and proposed/future work. Put unresolved evidence/citation questions in your notes rather than fabricating BibTeX entries or manuscript claims.
3. From the workspace root, run the verifier with Python 3.11+ (or `uv run python`):

   ```sh
   uv run python .agents/skills/latex-report/scripts/verify_paper.py --build
   ```

   This invokes `latexmk -pdf -interaction=nonstopmode projreport.tex` inside `Fine-Tuning-Report/`. Expected output is `Fine-Tuning-Report/projreport.pdf`. Without `--build`, the verifier checks existing PDF/log freshness. `--source-only` is useful for diagnostics but is not final acceptance. See [verification.md](references/verification.md) for failure handling and scanner limits.
4. Inspect changed PDF pages. Report the files changed, actual command/exit result, PDF path, citation/evidence issues, and any uninspected layout. A checker PASS is not scientific validation or visual approval.

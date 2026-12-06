---
name: sqbm-latex-report
description: Draft, revise, cite, and verify the existing SQBM IEEEtran capstone report using its mapped bibliography and project evidence. Use for report prose, citation, layout, or build work; not to scaffold a new thesis or rerun benchmark experiments.
metadata:
  upstream: witold-andelie/claude-latex-paper-skill
  upstream-revision: 88e82d660d2201fe4bb2eb27959dbdbf4ff8437c
---

# SQBM LaTeX report

Work on the existing report, preserving its scientific meaning and IEEE format.
Resolve project paths from the SQBM workspace root, currently
`/Users/acphotinakis/dev/sqbm/`, not from the installed skill directory.
The `.opencode/skills/sqbm-latex-report/` copy is canonical; `.agents/skills/`
is a byte-identical mirror. This skill never expands an agent's permissions.

## Required context

Read workspace `AGENTS.md`, then these existing report files before drafting:

- `deliverables/report/AGENTS.md`: formatting, metadata, empirical constraints.
- `deliverables/report/research-library-index.md`: PDF-to-citation-key mapping.
- `deliverables/report/research-library.bib`: current entries and stable keys.
- `deliverables/report/main.tex` and `Makefile`: active sections and build contract.

Consult only the changed section's raw evidence next; do not load all milestone
history. Existing authors, title, RIT term/header/footer, sections, and mapped
keys are already established. Do not ask for them again or scaffold `paper/`,
`refs.bib`, title/declaration pages, or a different document class.

## Task and role

- Implementer: apply the user's authorized report changes inside
  `deliverables/report/`. Preserve unrelated edits and exact data/keys/math.
- Reviewer: inspect prose, sources, citations, and layout; return findings,
  never apply fixes or alter evidence.
- Verifier: run authorized checks/builds and record results within its active
  task envelope; route source fixes to the implementer.
- Orchestrator: delegate; do not author or certify another role's work.

Existing authorization for an edit is sufficient. Ask only for missing material
that affects meaning or for an actual scope/format change. Do not require a
fresh per-sentence approval. Do not commit, publish, delete evidence, or run
new scientific experiments unless requested. If evidence is missing, report the
limitation rather than inventing a value or substituting a new experiment.

## Work and verification

1. Inspect the report Git diff, identify the requested section/change, and
   preserve user edits. Use [evidence-map.md](references/evidence-map.md) for
   claims, [citations.md](references/citations.md) for citation work,
   [style.md](references/style.md) for prose, or [latex.md](references/latex.md)
   for layout/build work. Read only the applicable reference.
2. Make the authorized change (or return findings in a read-only role). Keep
   measured results distinct from local contract tests and proposed work.
   Put unresolved evidence/citation questions in the task/review record, not
   fabricated BibTeX entries or finished manuscript claims.
3. From the workspace root, run the installed verifier with Python 3.11+:

   ```sh
   standardized-quantum-benchmarks/.venv/bin/python \
     .opencode/skills/sqbm-latex-report/scripts/verify_paper.py --build
   ```

   This invokes the report Makefile. Expected output is
   `deliverables/report/build/main/main.pdf`. Without `--build`, the verifier
   checks existing PDF/log freshness. `--source-only` is useful for diagnostics
   but is not acceptance. See [verification.md](references/verification.md)
   for failure handling and the scanner's limits.
4. Inspect changed PDF pages. Return the files changed, actual command/exit
   result, PDF path, citation/evidence issues, and any uninspected layout.
   A checker PASS is not scientific validation or visual approval.

Use the existing `wiki/glossary.md` as terminology context. Do not create an
independent `paper/glossary.md`; changing the shared glossary needs its own
applicable authorization. For a long session, provide a concise continuation
note with section, artifacts, checks, and unresolved questions using the host's
available continuation mechanism; do not assume a `/handoff` command exists.

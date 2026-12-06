# Verification and honest acceptance

Use `scripts/verify_paper.py` from the loaded skill directory with `uv run python` or any Python 3.11+ interpreter. The script auto-discovers `Fine-Tuning-Report/projreport.tex` from its location; an explicit report directory can be supplied for isolated tests. It never writes source files; only `--build` invokes `latexmk` and updates build artifacts.

```sh
# From the workspace root: source checks + latexmk build + artifact/log checks.
uv run python .agents/skills/latex-report/scripts/verify_paper.py --build
# Read-only source diagnostics; this is not final acceptance.
uv run python .agents/skills/latex-report/scripts/verify_paper.py --source-only
# Regression tests operate in temporary directories, without editing the report.
uv run python .agents/skills/latex-report/scripts/test_verify_paper.py
```

Hard failures include absent/empty source, missing literal inputs, incompatible `acmart` configuration, malformed/duplicate loaded bibliography entries, unresolved cites/labels/visible debt markers, failed compilation, absent/stale PDF/log, and TeX/BibTeX citation/reference errors.

The scanner supports literal braced `\input`, `\include`, and `\bibliography` commands, nested BibTeX braces/quotes and strings. It is not a TeX interpreter, a scholarly metadata service, or an empirical validator. Use the real build for TeX semantics and inspect the PDF/evidence for support. Failing checks are never fixed by changing the checker to accept bad output. Do not claim visual approval without viewing the PDF.

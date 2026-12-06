# Verification and honest acceptance

Use `scripts/verify_paper.py` from the loaded skill directory, with the code
repository's `.venv/bin/python` or another available Python 3.11+ interpreter.
The installed script finds the workspace from its location; an explicit report
directory can be supplied for isolated tests. It never writes source files.
Only `--build` invokes the report's existing Makefile and creates build artifacts.

```sh
# From the workspace root: source checks + actual build + artifact/log checks.
standardized-quantum-benchmarks/.venv/bin/python \
  .opencode/skills/sqbm-latex-report/scripts/verify_paper.py --build
# Read-only source diagnostics; this is not final acceptance.
standardized-quantum-benchmarks/.venv/bin/python \
  .opencode/skills/sqbm-latex-report/scripts/verify_paper.py --source-only
# Regression tests operate in temporary directories, without editing the report.
standardized-quantum-benchmarks/.venv/bin/python \
  .opencode/skills/sqbm-latex-report/scripts/test_verify_paper.py
```

Hard failures include absent/empty source, missing literal inputs, incompatible
IEEE configuration, malformed/duplicate loaded bibliography entries, unresolved
cites/labels/visible debt markers, failed compilation, absent/stale PDF/log,
and TeX/BibTeX citation/reference errors. Non-active archives and undeclared
bibliographies cannot make a citation pass. Empty directories cannot pass.
Unused library entries, legitimate Unicode names, and normal table emphasis are
not hard failures. Bibliography locator warnings are inspection prompts, not
proof of fabrication. Layout warnings need changed-page inspection.

The scanner supports literal braced `\input`, `\include`, and `\bibliography`
commands, nested BibTeX braces/quotes and strings. It rejects dynamic/unbraced
input paths and `\includeonly` rather than pretending to resolve TeX expansion.
It is not a TeX interpreter, a scholarly metadata service, or an empirical
validator. Use the real build for TeX semantics and inspect the paper/evidence
for support. Failing checks are never fixed by changing the checker to accept
bad output. Do not claim visual approval without viewing the PDF.

Implementer fixes within authorized report scope. Reviewer returns findings;
verifier records commands/results in its allowed task record and routes fixes
back to the implementer. Neither a skill nor a shell approval broadens write
permissions. An accepted edit needs no redundant per-item approval, but changing
scientific meaning, scope, or mandated format must follow the user's directions.
If context becomes too long, save a concise handoff through the host's available
mechanism; no Claude-specific slash command is assumed.

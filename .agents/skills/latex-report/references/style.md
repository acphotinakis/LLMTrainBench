# Restrained technical prose

Adapted from the upstream skill's style guidance (see LICENSE). Preserve prose
that already reads clearly. Fix a section's purpose and paragraph logic before
polishing individual words. Prefer connected prose; use lists only for genuinely
parallel steps, requirements, or parameters.

Keep mathematical expressions, numerical values, units, uncertainty statements,
LaTeX labels/citations, filenames, and code identifiers unchanged during a
style-only pass. Domain words such as robust, compiler, fidelity, and validation
may have precise meanings; do not replace them from a blacklist. Limit decorative
emphasis without altering legitimate IEEE table headings, definitions, or math.
Do not rewrite author comments as manuscript claims.

Explain what was implemented, what was measured, and what remains proposed.
Qualify comparisons by case, SDK, seed schedule, host, and timing boundary.
Preserve negative findings and scientific limitations. Both named authors and
the existing author block remain intact; do not impose a single-author framing.

The abstract states problem, method, observed results, and scope. Introduction
motivates questions/contributions; architecture explains reproducible contracts;
evaluation reports observed evidence; discussion interprets limits and threats;
related work identifies supported differences; conclusion adds no new results.
Do not force another report skeleton or shorten a necessary qualification merely
to meet a word-count rule. Use the existing wiki glossary as context instead of
creating a second glossary for the skill.

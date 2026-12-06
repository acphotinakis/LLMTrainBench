# Stable mapped citations

Read the report's `research-library-index.md`, `research-library.bib`, and
active `main.tex`. Search existing keys and local `research/sources/` PDFs
before searching externally. The index maps 27 local PDFs to 26 works;
`Patel2025` is an additional existing library entry, not a mapped local PDF.
Both Amico PDF versions map to `Amico2023`, not two separate contributions.

Preserve existing keys. Add verified new entries to `research-library.bib`,
not a new `refs.bib`; preserve `IEEEabrv` before `research-library` and use
IEEEtran/BibTeX. An unused entry in the research library is normal. Do not
insert `\nocite{*}` to inflate references or delete uncited works automatically.

For a new or disputed entry, inspect DOI/arXiv/publisher/author-institution
metadata and the actual paper for the cited claim. Use the host's available
search/fetch tools; a discovery search result or citation from memory is not
verification. Record identifier, metadata source, and relevant section/page.
Do not re-fetch every previously verified key merely to polish prose.

If a claim or citation cannot be verified, record the unresolved issue in the
active task/review record, or qualify/remove the claim only within the user's
scope. Do not invent fields or insert `PLACEHOLDER_` keys into a finished
manuscript. Do not silently merge different works or rename an existing key.
Keep math, reference commands, and bibliography keys intact during style passes.

The script checks only the active manuscript and declared bibliographies.
It cannot establish that a paper exists or supports a scientific claim; the
source-level citation check, BibTeX build, and human source inspection complement
one another.

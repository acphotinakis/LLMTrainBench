## Description

<!-- Summarize what this PR changes and why. -->

## Changes

-

## How to test

```bash
uv run python -m unittest discover -s tests
```

## Checklist

- [ ] Added or updated `unittest` coverage in `tests/` for behavior changes
- [ ] Updated coupled files per the Maintenance matrix in `AGENTS.md` (e.g., `config/presets.py`, `src/models/factory.py`, `configs/`)
- [ ] Verified evaluation isolation if touching `src/financial_eval.py` or `src/training_data.py`
- [ ] Updated relevant docs in `docs/` or `README.md` if CLI flags or workflows changed

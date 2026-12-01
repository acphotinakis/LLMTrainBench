---
name: shipping-a-change
description: What to update when you change something in this repo, and what "done" requires. Use before opening a pull request.
---

# Shipping a change

## Add a new model preset or architecture
1. `config/presets.py` — add preset entry matching `default_config` keys in `config/config.py` (or add module under `src/models/`)
2. `src/models/factory.py` — register new architecture in `ARCHITECTURES` and `build_model()`
3. `src/models/modern/__init__.py` — export new modern components if added under `src/models/modern/`
4. `uv run python -m unittest discover -s tests` — verify

## When you change this, also change that
| Change | Also update |
|---|---|
| `config/config.py` | `config/presets.py`, `scripts/train_transformer.py` |
| `src/models/modern/` | `src/models/modern/__init__.py`, `src/models/factory.py` |
| `config/post_training_config.py` | `config/loader.py`, `configs/*.json`, `configs/smoke/*.json` |
| `src/financial_eval.py` | `src/training_data.py`, `tests/test_financial_eval.py`, `tests/test_local_training.py` |
| `ui/financial_results.py` | `ui/financial_dashboard.py`, `tests/test_financial_dashboard.py` |

## Done
- `uv run python -m unittest discover -s tests` exits 0
- Any behavior change ships with a `unittest` case in `tests/` that fails without the change
- Any change to a file in the Maintenance matrix updates its coupled files

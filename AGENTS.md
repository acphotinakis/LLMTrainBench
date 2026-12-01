# AGENTS.md

## Commands

Dependencies are managed with `uv` (`pyproject.toml`, Python `>=3.11`, `package = false`):

- Sync base environment: `uv sync` (add `--extra eval` for `lm-eval`, `--extra ui` for Streamlit)
- Run tests: `uv run python -m unittest discover -s tests`
- Scratch training smoke: `uv run python scripts/train_transformer.py --preset tiny --arch modern`
- Results dashboard: `uv run python -m streamlit run ui/financial_dashboard.py`

## Conventions

- **Run from repo root via `uv run python`**: `package = false` in `pyproject.toml`, so `llm_flow` is not installed as a site-package.
- **Post-training config precedence** (`config/loader.py`): `config/post_training_config.py` defaults < `configs/base.json` (or sibling `base.json` in `configs/smoke/`) < stage JSON < CLI `--field` overrides.
- **Evaluation isolation**: `src/training_data.py` must exclude frozen evaluation document hashes from `src/financial_eval.py` before sampling. Treat raw per-token losses from different tokenizers as non-comparable.
- **PR review patterns**: No merged PR review history exists yet; add `unittest` coverage in `tests/` for any behavior change.

## Adding a new preset, architecture, or stage

- **Preset**: Add an entry to `PRESETS` in `config/presets.py` using keys matching `default_config` in `config/config.py`.
- **Architecture**: Implement under `src/models/`, then register in `ARCHITECTURES` and `build_model()` in `src/models/factory.py`.
- **Post-training stage**: Add a dataclass in `config/post_training_config.py`, stage JSONs in `configs/` and `configs/smoke/`, and the module in `src/post_training/`.

## Common pitfalls

- Running `scripts/train_transformer.py` without `--preset` uses the ~3B parameter defaults in `config/config.py`.
- `PILE_TRAIN` and `PILE_DEV` in `config/presets.py` point to `data/financial-english-source-corpus/preprocessed/`, not the Pile or TinyStories.
- `ui/stages.py` is under development and references some unimplemented trainer scripts; verify CLI flags directly in `scripts/`.

## Documentation

Guides live in `docs/` (`docs/README.md`, `docs/LOCAL_TRAINING.md`, `docs/FINANCIAL_EVALUATION.md`, `docs/foundations/`, `docs/modern/`, `docs/howto/`) and are linked from `README.md`. No static site generator config is present.

## Maintenance matrix

| Change | Also update |
|---|---|
| `config/config.py` | `config/presets.py`, `scripts/train_transformer.py` |
| `src/models/modern/` | `src/models/modern/__init__.py`, `src/models/factory.py` |
| `config/post_training_config.py` | `config/loader.py`, `configs/*.json`, `configs/smoke/*.json` |
| `src/financial_eval.py` | `src/training_data.py`, `tests/test_financial_eval.py`, `tests/test_local_training.py` |
| `ui/financial_results.py` | `ui/financial_dashboard.py`, `tests/test_financial_dashboard.py` |

## Done means

- `uv run python -m unittest discover -s tests` exits 0
- Any behavior change ships with a `unittest` case in `tests/` that fails without the change
- Any change to a file in the Maintenance matrix updates its coupled files

## Never merges without a human

A person has to have **read this diff** before it lands. Telling an agent "merge it when you're done" is approving a goal, not this change — so it does not count for anything on this list. Everywhere else it counts fine, which is the point of having a list.

- Anything in `src/financial_eval.py` or `llm_flow_evaluation/` that alters frozen evaluation suites, scoring semantics, or saved benchmark results
- Anything in `src/checkpoint.py` or `scripts/train_transformer.py` that changes `torch.load` / checkpoint serialization format

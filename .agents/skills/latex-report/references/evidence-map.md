# LLM Flow claim-to-artifact map

Resolve paths from the `llm_flow` workspace root (`/Users/acphotinakis/Documents/Fall2026/MGIS489/project/llm_flow/`). Inspect the exact artifact immediately before writing a number. This map routes inspection; it does not turn unrun configs into measured results.

| Claim | Sources to inspect |
|---|---|
| Report structure & writing prompts | `Fine-Tuning-Report/LAYOUT.md`, `Fine-Tuning-Report/projreport.tex` |
| Project overview, CLI commands, eval isolation | `AGENTS.md`, `README.md`, `docs/LOCAL_TRAINING.md` |
| Financial corpus, preprocessing, splits, leakage prevention | `src/training_data.py`, `src/financial_eval.py`, `config/presets.py` |
| Scratch model architecture (RoPE, RMSNorm, GQA, ~51M params) | `src/models/`, `src/models/factory.py`, `config/config.py`, `config/presets.py` |
| Post-training / LoRA / QLoRA configs & stages | `config/post_training_config.py`, `config/loader.py`, `configs/`, `configs/smoke/`, `src/post_training/` |
| Training scripts & compute setup | `scripts/train_scratch.py`, `docs/LOCAL_TRAINING.md` |
| Evaluation methodology & metrics (BPB, task accuracy, benchmarks) | `src/financial_eval.py`, `llm_flow_evaluation/`, `docs/FINANCIAL_EVALUATION.md`, `docs/COLAB_MODEL_COMPARISON.md` |
| Measured results & dashboard summaries | `ui/financial_results.py`, saved run/eval JSONs or logs on disk |
| Unit tests & contract checks | `tests/` (`uv run python -m unittest discover -s tests`) |

Keep these distinct:

- **Configured/implemented** (architectures, hyperparameters, presets, training pipelines in `config/` and `src/`) vs. **measured** (actual metrics from completed training/eval logs on disk).
- **Smoke runs** (`configs/smoke/`) vs. **full runs** (`configs/`).
- **Unit tests** (`tests/`) verify code contracts, not model accuracy or benchmark performance.
- **Tokenizer comparability**: per-token losses from different tokenizers (scratch vs. Qwen 2.5, SmolLM2, Pythia) are not directly comparable; use bits per byte (BPB) or task-level metrics.

Retain negative results, hardware constraints (Apple Silicon / 48 GB unified memory), and limitations. No training or evaluation rerun is authorized by this skill unless explicitly requested.

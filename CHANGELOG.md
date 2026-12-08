# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `build_suite.py --sources` restricts a frozen suite to listed corpus sources with an even per-source split (`src/financial_eval.py`)
- `LLM_FLOW_SOURCE_ROOT` read-only path relocation for evaluating experiments on another machine (`src/experiments.py`)
- `experiment.py evaluate --dtype {auto,float32,bfloat16}`; FP32 disables TF32 matmuls
- `scripts/run_eval_fix.sh` and `requirements-eval.txt` for re-evaluating on a financial-only suite on 1-2 GPUs
- Local pretrained LoRA fine-tuning and shared evaluation workflow (`docs/LOCAL_TRAINING.md`, `src/local_finetune.py`, `src/financial_eval.py`)
- Streamlit financial evaluation results dashboard (`ui/financial_dashboard.py`, `ui/financial_results.py`)
- Colab LoRA fine-tuning and evaluation notebooks (`qwen25_financial_qlora_colab.ipynb`, `pythia_410m_financial_lora_colab.ipynb`, `smollm2_360m_financial_lora_colab.ipynb`, `evaluate_financial_models_colab.ipynb`)

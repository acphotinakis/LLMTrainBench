#!/usr/bin/env bash
# Re-evaluate cloud_financial_{small,medium,large}_v1 on a financial-only shared suite, on 1-2 GPUs
# (e.g. GH200), from a copy of the repo on a different machine than the one that trained them.
#
#   scripts/run_eval_fix.sh prefetch   # login node with internet: cache base models + tiktoken BPE
#   scripts/run_eval_fix.sh suite      # build + freeze the financial suite (CPU only, minutes)
#   scripts/run_eval_fix.sh eval       # evaluate all three tiers on the available GPUs
#   scripts/run_eval_fix.sh all        # suite, then eval
#
# Settings (environment variables):
#   LLM_FLOW_SOURCE_ROOT  checkout root recorded in the experiments (default: the P4 server's path)
#   PARQUET_DIR           raw corpus shards; names and sizes must match the training copy
#   SUITE_DIR             new suite folder (must not exist yet for `suite`)
#   SOURCES               raw `dataset` labels to evaluate on
#   GPUS                  GPUs to use (default: all visible, max 2 used)
#   PY                    python command (e.g. "uv run python" or a venv's python)
set -euo pipefail
cd "$(dirname "$0")/.."

export LLM_FLOW_SOURCE_ROOT="${LLM_FLOW_SOURCE_ROOT:-/home/stu5/s0/acp7795/Documents/llm_flow}"
PARQUET_DIR="${PARQUET_DIR:-data/financial-english-source-corpus/raw}"
SUITE_DIR="${SUITE_DIR:-llm_flow_evaluation/suites/financial_union_v2}"
SOURCES="${SOURCES:-10k bloomberg_financial_news}"
PY="${PY:-python}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$PWD/.cache/tiktoken}"
# Same FP32 protocol as the Tesla P4 run: no TF32 (NGC PyTorch containers enable it by default).
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 NVIDIA_TF32_OVERRIDE=0
EXPERIMENTS=(cloud_financial_small_v1 cloud_financial_medium_v1 cloud_financial_large_v1)

others() {
  local name
  for name in "${EXPERIMENTS[@]}"; do [[ "$name" != "$1" ]] && printf '%s ' "$name"; done
}

prefetch() {
  mkdir -p "$TIKTOKEN_CACHE_DIR"
  $PY - "${EXPERIMENTS[@]}" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import tiktoken
from huggingface_hub import snapshot_download
from src.experiments import Experiment

tiktoken.get_encoding("r50k_base")
models = set()
for name in sys.argv[1:]:
    registry = Experiment(name).registry()
    for model, attempt in registry["selected_runs"].items():
        config = json.loads((Path(registry["runs"][model][attempt]["path"]) / "run_config.json").read_text())
        if config.get("kind") != "scratch":
            models.add((config["MODEL_ID"], config["model_sha"]))
for repo_id, revision in sorted(models):
    print("Caching", repo_id, revision, flush=True)
    snapshot_download(repo_id, revision=revision)
print("Prefetch complete.")
EOF
}

build_suite() {
  # shellcheck disable=SC2086
  $PY scripts/build_suite.py --experiments "${EXPERIMENTS[@]}" --parquet-dir "$PARQUET_DIR" \
    --output-dir "$SUITE_DIR" --documents 1000 --questions 500 --scan-rows 2400000 --sources $SOURCES
}

evaluate_one() {  # gpu experiment
  mkdir -p logs
  echo "[gpu $1] evaluating $2 (log: logs/eval_fix_$2.log)"
  # shellcheck disable=SC2046
  CUDA_VISIBLE_DEVICES="$1" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}" \
    $PY scripts/experiment.py evaluate "$2" --device cuda --dtype float32 \
    --suite "$SUITE_DIR/suite.json" --compare-experiments $(others "$2") > "logs/eval_fix_$2.log" 2>&1
}

evaluate_all() {
  [[ -f "$SUITE_DIR/suite.json" ]] || { echo "No suite at $SUITE_DIR; run '$0 suite' first." >&2; exit 1; }
  local gpus="${GPUS:-$(nvidia-smi -L | wc -l)}"
  if (( gpus >= 2 )); then
    # Large takes about as long as small + medium together.
    evaluate_one 0 cloud_financial_large_v1 & local large=$!
    { evaluate_one 1 cloud_financial_small_v1 && evaluate_one 1 cloud_financial_medium_v1; } & local rest=$!
    local status=0
    wait "$large" || status=1
    wait "$rest" || status=1
    (( status == 0 )) || { echo "An evaluation failed; see logs/eval_fix_*.log" >&2; exit 1; }
  else
    local name
    for name in cloud_financial_large_v1 cloud_financial_medium_v1 cloud_financial_small_v1; do
      evaluate_one 0 "$name"
    done
  fi
  echo "Done. New results: experiments/*/evaluations/<newest eval_*>/results/"
}

case "${1:-all}" in
  prefetch) prefetch ;;
  suite) build_suite ;;
  eval) evaluate_all ;;
  all) build_suite && evaluate_all ;;
  *) echo "usage: $0 {prefetch|suite|eval|all}" >&2; exit 2 ;;
esac

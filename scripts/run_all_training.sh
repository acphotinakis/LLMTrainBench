#!/usr/bin/env bash
# Freeze all holdouts before sampling any size; run model jobs sequentially.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
DEVICE=auto
GPUS=1
SMOKE=0
DRY_RUN=0
DOWNLOAD=0
SCRATCH_STEPS=""
SCRATCH_BATCH=""
SCRATCH_ACCUM=""
SCRATCH_EVAL_EVERY=""
SCRATCH_CHECKPOINT_EVERY=""
SCRATCH_FINAL_EVAL_ITERS=""
SCRATCH_EVAL_ITERS=""
BATCH=1
ACCUM=8

usage() {
  cat <<'HELP'
Usage: bash scripts/run_all_training.sh [options]
  --dry-run             Print commands without running or writing files
  --smoke               Train each model for two optimizer steps
  --download            Download corpus first (otherwise raw shards must exist)
  --device auto|mps|cuda|cpu   Default: auto
  --gpus N              Processes on one NVIDIA machine (default: 1)
  --batch-size N        Per-device microbatch for both trainers (default: 1)
  --grad-accum N        Accumulation for both trainers (default: 8)
  --scratch-steps N     Override scratch preset budgets; LoRA uses JSON budgets
  --scratch-batch-size N      Override --batch-size for train_scratch.py
  --scratch-grad-accum N      Override --grad-accum for train_scratch.py
  --scratch-eval-every N      Pass --eval-every N to train_scratch.py
  --scratch-checkpoint-every N Pass --checkpoint-every N to train_scratch.py
  --scratch-final-eval-iters N Pass --final-eval-iters N to train_scratch.py
  --scratch-eval-iters N      Pass --set t_eval_iters=N to train_scratch.py
  --help
Runs small, medium, and large data preparation, both Qwen sizes, Pythia,
SmolLM2, and one scratch model per size. Large LoRA defaults to one epoch.
All suites are frozen first. Existing samples/suites are validated, not replaced.
Start fresh or retain original holdouts; bootstrap does not audit old model runs.
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    --download) DOWNLOAD=1; shift ;;
    --device|--gpus|--batch-size|--grad-accum|--scratch-steps|--scratch-batch-size|--scratch-grad-accum|--scratch-eval-every|--scratch-checkpoint-every|--scratch-final-eval-iters|--scratch-eval-iters)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in
        --device) DEVICE="$2" ;;
        --gpus) GPUS="$2" ;;
        --batch-size) BATCH="$2" ;;
        --grad-accum) ACCUM="$2" ;;
        --scratch-steps) SCRATCH_STEPS="$2" ;;
        --scratch-batch-size) SCRATCH_BATCH="$2" ;;
        --scratch-grad-accum) SCRATCH_ACCUM="$2" ;;
        --scratch-eval-every) SCRATCH_EVAL_EVERY="$2" ;;
        --scratch-checkpoint-every) SCRATCH_CHECKPOINT_EVERY="$2" ;;
        --scratch-final-eval-iters) SCRATCH_FINAL_EVAL_ITERS="$2" ;;
        --scratch-eval-iters) SCRATCH_EVAL_ITERS="$2" ;;
      esac
      shift 2 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$DEVICE" in auto|mps|cuda|cpu) ;; *) echo "Invalid device" >&2; exit 2 ;; esac
for number in "$GPUS" "$BATCH" "$ACCUM" "${SCRATCH_STEPS:-1}" "${SCRATCH_BATCH:-1}" "${SCRATCH_ACCUM:-1}" "${SCRATCH_EVAL_EVERY:-1}" "${SCRATCH_CHECKPOINT_EVERY:-1}" "${SCRATCH_FINAL_EVAL_ITERS:-1}" "${SCRATCH_EVAL_ITERS:-1}"; do
  [[ "$number" =~ ^[1-9][0-9]*$ ]] || { echo "Counts must be positive integers" >&2; exit 2; }
done
if [[ "$GPUS" -gt 1 ]]; then
  [[ "$DEVICE" == auto || "$DEVICE" == cuda ]] || { echo "--gpus > 1 requires CUDA" >&2; exit 2; }
  DEVICE=cuda
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
fi

RUN_ID="$(date -u +%Y%m%d_%H%M%S)_$$"
RUN_ROOT="runs/batch_${RUN_ID}"
UV=(uv run --extra cuda --extra eval --extra ui)
TRAIN=(python -u)
if [[ "$GPUS" -gt 1 ]]; then
  TRAIN=(torchrun --standalone --nnodes=1 "--nproc-per-node=$GPUS")
fi
execute() {
  printf '+ '; printf '%q ' "$@"; printf '\n'
  if [[ "$DRY_RUN" == 0 ]]; then "$@"; fi
}
if [[ "$DRY_RUN" == 0 ]]; then
  command -v uv >/dev/null || { echo "Install uv first" >&2; exit 1; }
  mkdir -p "logs/batch_${RUN_ID}"
  exec > >(tee "logs/batch_${RUN_ID}/console.log") 2>&1
  trap 'echo "Batch failed at line $LINENO; completed runs remain under $RUN_ROOT" >&2' ERR
fi
if [[ "$DOWNLOAD" == 1 ]]; then
  execute "${UV[@]}" python scripts/data_download.py --max_train_files 23 --workers 8
elif [[ "$DRY_RUN" == 0 ]]; then
  compgen -G 'data/financial-english-source-corpus/raw/*.parquet' >/dev/null || {
    echo "Raw corpus missing. Run again with --download." >&2; exit 1;
  }
fi

# Creating a suite after sampling can invalidate an earlier sample's exclusions.
for size in small medium large; do
  execute "${UV[@]}" python scripts/build_suite.py --config "configs/suites/$size.json"
done
for size in small medium large; do
  execute "${UV[@]}" python scripts/prepare_data.py --config "configs/data/$size.json"
done

for size in small medium large; do
  for model in qwen25_05b qwen25_15b pythia_410m smollm2_360m; do
    flags=()
    if [[ "$SMOKE" == 1 ]]; then
      flags=(--max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2)
    fi
    execute "${UV[@]}" "${TRAIN[@]}" scripts/finetune_lora.py \
      --config "configs/experiments/$size/$model.json" --device "$DEVICE" \
      --batch-size "$BATCH" --grad-accum "$ACCUM" \
      --output-dir "$RUN_ROOT/$size/$model" "${flags[@]}"
  done
  scratch_batch="${SCRATCH_BATCH:-$BATCH}"
  scratch_accum="${SCRATCH_ACCUM:-$ACCUM}"
  flags=()
  if [[ -n "$SCRATCH_STEPS" ]]; then flags+=(--steps "$SCRATCH_STEPS"); fi
  if [[ -n "$SCRATCH_EVAL_EVERY" ]]; then flags+=(--eval-every "$SCRATCH_EVAL_EVERY"); fi
  if [[ -n "$SCRATCH_CHECKPOINT_EVERY" ]]; then flags+=(--checkpoint-every "$SCRATCH_CHECKPOINT_EVERY"); fi
  if [[ -n "$SCRATCH_FINAL_EVAL_ITERS" ]]; then flags+=(--final-eval-iters "$SCRATCH_FINAL_EVAL_ITERS"); fi
  if [[ -n "$SCRATCH_EVAL_ITERS" ]]; then flags+=(--set "t_eval_iters=$SCRATCH_EVAL_ITERS"); fi
  if [[ "$SMOKE" == 1 ]]; then
    flags=(--steps 2 --eval-every 2 --checkpoint-every 1 --final-eval-iters 2 --set t_eval_iters=2)
  fi
  execute "${UV[@]}" "${TRAIN[@]}" scripts/train_scratch.py \
    --config "configs/scratch/$size.json" --device "$DEVICE" \
    --batch-size "$scratch_batch" --grad-accum "$scratch_accum" \
    --set context_length=512 --set t_context_length=512 \
    --run-root "$RUN_ROOT/$size/scratch" "${flags[@]}"
done
if [[ "$DRY_RUN" == 0 ]]; then
  "${UV[@]}" python - "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path
from src.financial_eval import load_runs

root = Path(sys.argv[1])
for size in ('small', 'medium', 'large'):
    manifest = {}
    for model in ('qwen25_05b', 'qwen25_15b', 'pythia_410m', 'smollm2_360m', 'scratch'):
        paths = list((root / size / model).glob('run_*'))
        if len(paths) != 1 or json.loads((paths[0] / 'run_status.json').read_text())['status'] != 'complete':
            raise ValueError(f'Expected one completed run: {size}/{model}')
        manifest[model] = str(paths[0].resolve())
    load_runs(manifest)
    path = root / size / 'evaluation_runs.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('Evaluation manifest:', path)
PY
fi
if [[ "$DRY_RUN" == 1 ]]; then
  echo "Dry run complete. No jobs launched. Planned outputs: $RUN_ROOT"
else
  echo "Batch complete. Model outputs: $RUN_ROOT"
fi

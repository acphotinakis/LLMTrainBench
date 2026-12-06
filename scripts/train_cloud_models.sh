#!/usr/bin/env bash
# Run with nohup once around this script; model jobs run sequentially.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

resume=()
case "${1:-}" in
  "") ;;
  --resume) resume=(--resume-pending) ;;
  -h|--help)
    echo "Usage: bash scripts/train_cloud_models.sh [--resume]"
    echo "Train all five models, small/medium/large, sequentially on 10 CUDA GPUs."
    exit 0 ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Expected at most one argument: --resume" >&2
  exit 2
fi

mkdir -p logs
sizes=(small medium large)
models=(qwen05b qwen pythia smollm2 scratch)
uv_command=(uv run --extra cuda python -u scripts/experiment.py)

# Freeze every test suite before sampling any training data.
for size in "${sizes[@]}"; do
  "${uv_command[@]}" init "cloud_financial_${size}_v1" \
    --size "$size" --models "${models[@]}" --reuse
done
for size in "${sizes[@]}"; do
  "${uv_command[@]}" freeze "cloud_financial_${size}_v1"
done
for size in "${sizes[@]}"; do
  "${uv_command[@]}" prepare "cloud_financial_${size}_v1" --reuse
done

for size in "${sizes[@]}"; do
  for model in "${models[@]}"; do
    flags=(--batch-size 2 --grad-accum 1)
    if [[ "$model" == scratch ]]; then
      flags=(--steps 1000 --batch-size 8 --grad-accum 1
        --eval-every 100 --checkpoint-every 100
        --final-eval-iters 20 --eval-iters 20)
    fi
    label="$model"
    [[ "$model" != qwen ]] || label=qwen15b
    log="logs/${size}_${label}.log"
    echo "Training $size/$model; log: $log"
    "${uv_command[@]}" train "cloud_financial_${size}_v1" \
      --model "$model" --device cuda --nproc 10 \
      "${flags[@]}" ${resume[@]+"${resume[@]}"} >> "$log" 2>&1
    echo "Finished $size/$model"
  done
done
echo "All training complete. Outputs: experiments/cloud_financial_{small,medium,large}_v1/"

uv run python scripts/finetune_lora.py \
  --config configs/experiments/small/pythia_410m.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2

uv run python scripts/finetune_lora.py \
  --config configs/experiments/small/qwen25_05b.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2

uv run python scripts/finetune_lora.py \
  --config configs/experiments/small/smollm2_360m.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2

uv run python pythia_410m_financial_lora_local.py \
  --config configs/local/pythia410m.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2


uv run python qwen25_financial_qlora_local.py \
  --config configs/local/qwen05b_mps.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2


uv run python smollm2_360m_financial_lora_local.py \
  --config configs/local/smollm2360m.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2
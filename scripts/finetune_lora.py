"""Unified local LoRA fine-tuning entrypoint for pretrained Hugging Face models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.local_finetune import main, parse_args, run_inference, train

__all__ = ["main", "parse_args", "run_inference", "run_training"]

run_training = train

if __name__ == "__main__":
    main()

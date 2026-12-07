"""Generate text from scratch checkpoints, LoRA runs, or Hugging Face models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.generate import main

if __name__ == '__main__':
    main()

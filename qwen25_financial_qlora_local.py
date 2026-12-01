from pathlib import Path

from src.local_finetune import main, parse_args, run_inference, train

__all__ = ["main", "parse_args", "run_inference", "run_training"]

run_training = train

if __name__ == "__main__":
    main(default_config=Path(__file__).resolve().parent / "configs/local/qwen15b.json")

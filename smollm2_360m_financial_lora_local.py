from pathlib import Path

from src.local_finetune import main

if __name__ == "__main__":
    main(default_config=Path(__file__).resolve().parent / "configs/local/smollm2360m.json")

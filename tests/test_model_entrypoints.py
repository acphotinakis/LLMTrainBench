import json
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class ModelEntrypointTests(unittest.TestCase):
    def invoke(self, flags=()):
        filename = "scripts/finetune_lora.py"
        with patch.object(sys, "argv", [filename, *flags]), patch("src.local_finetune.train") as train:
            runpy.run_path(str(Path(filename).resolve()), run_name="__main__")
            return train.call_args.args[0]

    def test_defaults_match_experiment_configs(self):
        for config_path, model in (
            ("configs/experiments/medium/qwen25_15b.json", "Qwen/Qwen2.5-1.5B"),
            ("configs/experiments/medium/pythia_410m.json", "EleutherAI/pythia-410m"),
            ("configs/experiments/medium/smollm2_360m.json", "HuggingFaceTB/SmolLM2-360M"),
        ):
            with self.subTest(model=model):
                args = self.invoke(["--config", config_path])
                self.assertEqual(args.model_id, model)
                self.assertEqual(args.device, "auto")
                self.assertEqual(args.max_steps, 100)
                config = json.loads(Path(config_path).read_text())
                self.assertEqual(args.batch_size, config["batch_size"])
                self.assertEqual(args.grad_accum, config["grad_accum"])

    def test_cli_overrides_config_budget_and_output(self):
        args = self.invoke(
            [
                "--config",
                "configs/experiments/medium/pythia_410m.json",
                "--epochs",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                "runs/custom",
            ]
        )
        self.assertEqual(args.epochs, 1)
        self.assertIsNone(args.max_steps)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.output_dir, "runs/custom")

    def test_small_tier_config_sets_reduced_budget(self):
        args = self.invoke(["--config", "configs/experiments/small/qwen25_05b.json", "--max-steps", "2"])
        self.assertEqual(args.model_id, "Qwen/Qwen2.5-0.5B")
        self.assertEqual(args.block_size, 512)
        self.assertEqual(args.max_steps, 2)


if __name__ == "__main__":
    unittest.main()

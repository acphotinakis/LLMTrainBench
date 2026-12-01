import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class ModelEntrypointTests(unittest.TestCase):
    def invoke(self, filename, flags=()):
        with patch.object(sys, "argv", [filename, *flags]), patch("src.local_finetune.train") as train:
            runpy.run_path(str(Path(filename).resolve()), run_name="__main__")
            return train.call_args.args[0]

    def test_defaults_match_notebook_models(self):
        for filename, model in (
            ("qwen25_financial_qlora_local.py", "Qwen/Qwen2.5-1.5B"),
            ("pythia_410m_financial_lora_local.py", "EleutherAI/pythia-410m"),
            ("smollm2_360m_financial_lora_local.py", "HuggingFaceTB/SmolLM2-360M"),
        ):
            with self.subTest(model=model):
                args = self.invoke(filename)
                self.assertEqual(args.model_id, model)
                self.assertEqual(args.device, "auto")
                self.assertEqual(args.max_steps, 100)
                self.assertEqual(args.batch_size * args.grad_accum, 8)

    def test_cli_overrides_default_budget_and_output(self):
        args = self.invoke("pythia_410m_financial_lora_local.py",
                           ["--epochs", "1", "--device", "cpu", "--output-dir", "runs/custom"])
        self.assertEqual(args.epochs, 1)
        self.assertIsNone(args.max_steps)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.output_dir, "runs/custom")

    def test_explicit_config_replaces_entrypoint_default(self):
        args = self.invoke("qwen25_financial_qlora_local.py",
                           ["--config", "configs/local/qwen05b_mps.json", "--max-steps", "2"])
        self.assertEqual(args.model_id, "Qwen/Qwen2.5-0.5B")
        self.assertEqual(args.max_steps, 2)


if __name__ == "__main__":
    unittest.main()

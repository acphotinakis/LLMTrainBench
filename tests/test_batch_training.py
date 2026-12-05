import subprocess
import unittest
from pathlib import Path


class BatchTrainingTests(unittest.TestCase):
    def test_makefile_supports_named_and_legacy_evaluation(self):
        result = subprocess.run(['make', '-n', 'eval-small', 'EXPERIMENT_PREFIX=cloud'],
                                capture_output=True, text=True, check=True)
        self.assertIn('scripts/experiment.py', result.stdout)
        self.assertIn('evaluate "cloud_small_v1"', result.stdout)
        result = subprocess.run(['make', '-n', 'eval-small', 'BATCH_DIR=runs/legacy'],
                                capture_output=True, text=True, check=True)
        self.assertIn('scripts/evaluate_models.py', result.stdout)
        self.assertIn('runs/legacy/small/evaluation_runs.json', result.stdout)

    def test_dry_run_orders_all_suites_before_data_and_training(self):
        script = Path("scripts/run_all_training.sh").resolve()
        result = subprocess.run(["bash", str(script), "--dry-run"], cwd="/tmp",
                                capture_output=True, text=True, check=True)
        lines = result.stdout.splitlines()
        suites = [i for i, line in enumerate(lines) if "scripts/experiment.py freeze " in line]
        data = [i for i, line in enumerate(lines) if "scripts/experiment.py prepare " in line]
        training = [i for i, line in enumerate(lines) if "scripts/experiment.py train " in line and "--model scratch" not in line]
        scratch = [i for i, line in enumerate(lines) if "scripts/experiment.py train " in line and "--model scratch" in line]
        self.assertEqual((len(suites), len(data), len(training), len(scratch)), (3, 3, 12, 3))
        self.assertLess(max(suites), min(data))
        self.assertLess(max(data), min(training + scratch))

    def test_smoke_and_ddp_flags(self):
        result = subprocess.run(["bash", "scripts/run_all_training.sh", "--dry-run", "--smoke",
                                 "--device", "cuda", "--gpus", "2"],
                                capture_output=True, text=True, check=True)
        self.assertIn("--nproc 2", result.stdout)
        self.assertIn("--steps 2", result.stdout)
        self.assertIn("--steps 2", result.stdout)

    def test_reject_mps_distributed(self):
        result = subprocess.run(["bash", "scripts/run_all_training.sh", "--dry-run",
                                 "--device", "mps", "--gpus", "2"],
                                capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)

    def test_scratch_override_flags(self):
        result = subprocess.run(
            [
                "bash", "scripts/run_all_training.sh", "--dry-run",
                "--gpus", "10", "--batch-size", "1", "--grad-accum", "1",
                "--scratch-steps", "1000", "--scratch-batch-size", "8",
                "--scratch-grad-accum", "2", "--scratch-eval-every", "100",
                "--scratch-checkpoint-every", "100", "--scratch-final-eval-iters", "20",
                "--scratch-eval-iters", "20",
            ],
            capture_output=True, text=True, check=True,
        )
        lora_lines = [l for l in result.stdout.splitlines() if "scripts/experiment.py train " in l and "--model scratch" not in l]
        scratch_lines = [l for l in result.stdout.splitlines() if "scripts/experiment.py train " in l and "--model scratch" in l]
        self.assertEqual(len(lora_lines), 12)
        self.assertEqual(len(scratch_lines), 3)
        for line in lora_lines:
            self.assertIn("--batch-size 1 --grad-accum 1", line)
        for line in scratch_lines:
            self.assertIn("--batch-size 8 --grad-accum 2", line)
            self.assertIn("--steps 1000", line)
            self.assertIn("--eval-every 100", line)
            self.assertIn("--checkpoint-every 100", line)
            self.assertIn("--final-eval-iters 20", line)
            self.assertIn("--eval-iters 20", line)

    def test_resume_batch_skips_complete_and_resumes_checkpoint(self):
        import json
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Mark small/qwen25_05b as complete
            done = root / "small" / "qwen25_05b" / "run_1"
            done.mkdir(parents=True)
            (done / "run_status.json").write_text(json.dumps({"status": "complete"}))
            # Give large/qwen25_05b a valid checkpoint-200
            ckpt = root / "large" / "qwen25_05b" / "run_1" / "checkpoints" / "checkpoint-200"
            ckpt.mkdir(parents=True)
            (ckpt / "trainer_state.json").write_text("{}")

            result = subprocess.run(
                ["bash", "scripts/run_all_training.sh", "--dry-run", "--resume-batch", str(root)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("[resume] Skipping completed small/qwen25_05b", result.stdout)
            self.assertIn(f"--resume {ckpt}", result.stdout)
            self.assertNotIn(f"--output-dir {root}/small/qwen25_05b", result.stdout)


if __name__ == "__main__":
    unittest.main()

import subprocess
import unittest
from pathlib import Path


class BatchTrainingTests(unittest.TestCase):
    def test_dry_run_orders_all_suites_before_data_and_training(self):
        script = Path("scripts/run_all_training.sh").resolve()
        result = subprocess.run(["bash", str(script), "--dry-run"], cwd="/tmp",
                                capture_output=True, text=True, check=True)
        lines = result.stdout.splitlines()
        suites = [i for i, line in enumerate(lines) if "scripts/build_suite.py" in line]
        data = [i for i, line in enumerate(lines) if "scripts/prepare_data.py" in line]
        training = [i for i, line in enumerate(lines) if "scripts/finetune_lora.py" in line]
        scratch = [i for i, line in enumerate(lines) if "scripts/train_scratch.py" in line]
        self.assertEqual((len(suites), len(data), len(training), len(scratch)), (3, 3, 12, 3))
        self.assertLess(max(suites), min(data))
        self.assertLess(max(data), min(training + scratch))

    def test_smoke_and_ddp_flags(self):
        result = subprocess.run(["bash", "scripts/run_all_training.sh", "--dry-run", "--smoke",
                                 "--device", "cuda", "--gpus", "2"],
                                capture_output=True, text=True, check=True)
        self.assertIn("--nproc-per-node=2", result.stdout)
        self.assertIn("--max-steps 2", result.stdout)
        self.assertIn("--steps 2", result.stdout)

    def test_reject_mps_distributed(self):
        result = subprocess.run(["bash", "scripts/run_all_training.sh", "--dry-run",
                                 "--device", "mps", "--gpus", "2"],
                                capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()

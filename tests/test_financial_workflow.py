import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def training_app():
    from ui.workflow import train

    train(scratch=True)


def finetuning_app():
    from ui.workflow import train

    train()


def data_app():
    from ui.workflow import data

    data()


class WorkflowTests(unittest.TestCase):
    def test_home_uses_financial_workflow(self):
        with patch("ui.jobs.active_jobs", return_value=[]):
            app = AppTest.from_file(str(Path("ui/app.py").resolve())).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "Financial model experiments")
            self.assertNotIn("DPO", " ".join(x.value for x in app.markdown))

    def test_training_commands_use_current_scripts(self):
        for fn, script, flag in [(training_app, "scripts/train_scratch.py", "--data-sample"),
                                 (finetuning_app, "scripts/finetune_lora.py", "--sample")]:
            with self.subTest(script=script), patch("ui.workflow.job_controls") as controls:
                app = AppTest.from_function(fn).run()
                self.assertFalse(app.exception)
                args = controls.call_args.args[1]
                self.assertEqual(args[0], script)
                self.assertIn(flag, args)
                self.assertIn("2", args)

    def test_data_commands(self):
        with patch("ui.workflow.job_controls") as controls:
            app = AppTest.from_function(data_app).run()
            self.assertFalse(app.exception)
            self.assertIn("--bootstrap", controls.call_args.args[1])
            app.radio[0].set_value("Prepare training sample").run()
            self.assertFalse(app.exception)
            self.assertEqual(controls.call_args.args[1][0], "scripts/prepare_data.py")
            self.assertIn("--hdf5-dir", controls.call_args.args[1])

    def test_active_jobs_ignores_non_job_manifests(self):
        import json
        import tempfile
        from ui import jobs

        with tempfile.TemporaryDirectory() as tmp, patch("ui.jobs.JOB_DIR", tmp):
            Path(tmp, "financial_runs_123.json").write_text(json.dumps({"qwen": "runs/qwen/run_1"}))
            self.assertEqual(jobs.active_jobs(), [])
            self.assertIsNone(jobs.gpu_busy())


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def legacy_evaluation_app():
    from ui.evaluation_page import main

    main()


class EvaluationPageTests(unittest.TestCase):
    def test_launcher_writes_exact_manifest_and_rejects_changed_suite(self):
        from ui.evaluation_page import launch_evaluation

        with tempfile.TemporaryDirectory() as tmp, patch(
            "ui.evaluation_page.ROOT", Path(tmp)
        ), patch("ui.evaluation_page.importlib.util.find_spec", return_value=True), patch(
            "ui.jobs.status", return_value="none"
        ), patch("ui.jobs.gpu_busy", return_value=None), patch(
            "ui.evaluation_page.load_runs", return_value=([], set())
        ), patch("ui.evaluation_page.audit_suite"), patch(
            "ui.evaluation_page.suite_digest", return_value="verified"
        ), patch("ui.jobs.launch") as launch:
            suite = Path(tmp) / "suite.json"
            suite.write_text('{}')
            freeze = Path(tmp) / "freeze.json"
            freeze.write_text(json.dumps({"suite_sha256": "verified"}))
            selected = {"scratch": "/tmp/completed_scratch"}
            launch_evaluation(selected, suite, "cpu", 512)
            argv = launch.call_args.args[1]
            manifest = Path(argv[argv.index("--runs") + 1])
            self.assertEqual(json.loads(manifest.read_text()), selected)
            self.assertEqual(argv[argv.index("--context") + 1], "512")
            self.assertEqual(argv[argv.index("--output-root") + 1], str(Path(tmp) / "llm_flow_evaluation/results"))
            freeze.write_text(json.dumps({"suite_sha256": "changed"}))
            with self.assertRaises(ValueError):
                launch_evaluation(selected, suite, "cpu", 512)
            self.assertEqual(launch.call_count, 1)

    def test_select_and_launch_financial_runs(self):
        with patch("ui.evaluation_page.discover_runs", return_value={"qwen": "runs/qwen/run_1"}), patch(
            "ui.evaluation_page.discover_suites", return_value=[Path("suite.json")]
        ), patch("ui.evaluation_page.launch_evaluation") as launch, patch(
            "ui.jobs.status", return_value="none"
        ), patch("ui.jobs.gpu_busy", return_value=None), patch("ui.jobs.tail_log", return_value=""):
            app = AppTest.from_function(legacy_evaluation_app).run()
            self.assertFalse(app.exception)
            self.assertFalse(any("No checkpoints" in x.value for x in app.warning))
            app.button(key="launch_financial").click().run()
            self.assertFalse(app.exception)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], {"qwen": "runs/qwen/run_1"})

    def test_no_runs_disables_launch(self):
        with patch("ui.evaluation_page.discover_runs", return_value={}), patch(
            "ui.evaluation_page.discover_suites", return_value=[]
        ), patch("ui.jobs.status", return_value="none"), patch(
            "ui.jobs.gpu_busy", return_value=None
        ), patch("ui.jobs.tail_log", return_value=""):
            app = AppTest.from_function(legacy_evaluation_app).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button(key="launch_financial").disabled)


if __name__ == "__main__":
    unittest.main()

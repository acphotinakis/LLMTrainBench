import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.experiments import Experiment


def training_page():
    from ui.experiment_page import train

    train()


def evaluation_page():
    from ui.experiment_page import evaluate

    evaluate()


class ExperimentUiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exp = Experiment("ui_test", directory=Path(self.tmp.name) / "ui_test")
        self.exp.create("small", ["qwen", "pythia"])

    def test_train_calls_orchestrator(self):
        with patch("ui.experiment_page.experiment_picker", return_value=self.exp), patch(
            "ui.experiment_page.job_controls"
        ) as controls:
            app = AppTest.from_function(training_page).run()
            self.assertFalse(app.exception)
            args = controls.call_args.args[1]
            self.assertEqual(args[:3], ["scripts/experiment.py", "train", "ui_test"])
            self.assertEqual(args[args.index("--steps") + 1], "2")
            self.assertFalse(controls.call_args.args[3])

    def test_missing_models_disable_default_evaluation_and_subset_is_explicit(self):
        with patch.object(self.exp, "validate_run"), patch(
            "ui.experiment_page.experiment_picker", return_value=self.exp
        ), patch("ui.experiment_page.job_controls") as controls:
            first = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", first, "complete")
            second = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", second, "complete")
            app = AppTest.from_function(evaluation_page).run()
            self.assertFalse(app.exception)
            self.assertFalse(controls.call_args.args[3])
            app.checkbox[0].set_value(True).run()
            app.multiselect[0].set_value(["qwen"]).run()
            self.assertTrue(controls.call_args.args[3])
            args = controls.call_args.args[1]
            self.assertEqual(args[-2:], ["--models", "qwen"])
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], first)
            app.selectbox(key="attempt_ui_test_qwen").set_value(second).run()
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], first)
            app.button(key="select_ui_test_qwen").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], second)

    def test_experiment_results_discovered_without_legacy_root(self):
        from ui.financial_results import discover_tests
        with patch("ui.financial_results.ROOT", Path(self.tmp.name)):
            path = Path(self.tmp.name) / "experiments/ui_test/evaluations/eval_one/results"
            path.mkdir(parents=True)
            (path / "comparison.json").write_text(json.dumps([]))
            self.assertIn(path, discover_tests())

    def test_results_page_filters_named_experiments(self):
        from tests.test_financial_dashboard import SavedResultsFixture

        # Reuse a self-contained valid export, never a saved user benchmark.
        fixture = SavedResultsFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        from ui.financial_results import DEFAULT_RUN

        export = Path(self.tmp.name) / "experiments/ui_test/evaluations/eval_one/results"
        import shutil

        shutil.copytree(DEFAULT_RUN, export)
        with patch("ui.financial_results.discover_tests", return_value=[export]):
            app = AppTest.from_file(str(Path("ui/financial_dashboard.py").resolve())).run()
            self.assertFalse(app.exception)
            app.selectbox(key="results_experiment").set_value("ui_test").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), 6)

    def test_validation_selection_and_previewed_cleanup(self):
        from tests.test_run_retention import RetentionTests

        fixture = RetentionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        attempts = [fixture.attempt(loss) for loss in [5, 4, 3, 2, 1]]
        with patch("ui.experiment_page.experiment_picker", return_value=fixture.exp), patch(
            "ui.experiment_page.job_controls"
        ):
            app = AppTest.from_function(evaluation_page).run()
            self.assertFalse(app.exception)
            app.button(key="best_retention_qwen").click().run()
            self.assertEqual(fixture.exp.registry()["selected_runs"]["qwen"], attempts[-1][0])
            app.button(key="preview_retention_qwen").click().run()
            self.assertTrue(all(path.exists() for _, path in attempts))
            app.button(key="apply_prune_retention_qwen").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(attempts[0][1].exists())
            self.assertFalse(attempts[1][1].exists())
            self.assertTrue(all(path.exists() for _, path in attempts[2:]))


if __name__ == "__main__":
    unittest.main()

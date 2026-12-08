import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments import Experiment


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exp = Experiment("financial_test", directory=Path(self.tmp.name) / "financial_test")
        self.exp.create("small", ["qwen", "pythia"])

    def test_definition_is_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            self.exp.create("medium", ["scratch"])

    def test_first_success_selected_later_success_requires_selection(self):
        with patch.object(self.exp, "validate_run"):
            first = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", first, "complete")
            second = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", second, "complete")
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], first)
            self.exp.select("qwen", second)
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], second)
            third = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", third, "failed")
            with self.assertRaises(ValueError):
                self.exp.select("qwen", third)
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], second)

    def test_missing_models_require_explicit_subset(self):
        with patch.object(self.exp, "validate_run"):
            attempt = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", attempt, "complete")
            with self.assertRaisesRegex(ValueError, "pythia"):
                self.exp.selections()
            selected = self.exp.selections(["qwen"])
            self.assertEqual(list(selected), ["qwen"])
            with self.assertRaises(ValueError):
                self.exp.selections(["unknown"])

    def test_concurrent_same_model_and_incomplete_run_rejected(self):
        attempt = self.exp.reserve("qwen", {})
        with self.assertRaises(ValueError):
            self.exp.reserve("qwen", {})
        with self.assertRaises(ValueError):
            self.exp.select("qwen", attempt)
        self.exp.finish("qwen", attempt, "failed")
        with self.assertRaises(ValueError):
            self.exp.validate_run("qwen", Path(self.tmp.name))

    def test_failed_training_does_not_select(self):
        with patch.object(self.exp, "prepared"), patch("src.experiments.subprocess.run") as run:
            run.return_value.returncode = 1
            with self.assertRaises(RuntimeError):
                self.exp.train("qwen", steps=2)
        self.assertEqual(self.exp.registry()["selected_runs"], {})
        entry = next(iter(self.exp.registry()["runs"]["qwen"].values()))
        self.assertEqual(entry["status"], "failed")
        self.assertEqual(json.loads(Path(entry["config_path"]).read_text())["max_steps"], 2)

    def test_evaluation_snapshot_survives_selection_changes_and_failures(self):
        from src.experiments import write_json

        suite = self.exp.path / "suite"
        write_json(suite / "suite.json", {"documents": [], "questions": []})
        write_json(suite / "freeze.json", {"suite_sha256": "frozen"})
        with patch.object(self.exp, "validate_run"), patch.object(
            self.exp, "prepared", return_value={"sample_sha256": "sample", "suite_sha256": "frozen"}
        ), patch("src.experiments.load_runs", return_value=([], set())), patch(
            "src.experiments.audit_suite"
        ), patch("src.experiments.evaluate_runs") as evaluator:
            first = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", first, "complete")
            second = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", second, "complete")
            first_path = Path(self.exp.registry()["runs"]["qwen"][first]["path"])
            write_json(first_path / "run_config.json", {})
            write_json(first_path / "split_manifest.json", {})
            output = self.exp.evaluate(["qwen"], "cpu")
            snapshot = (output / "selection.json").read_bytes()
            self.exp.select("qwen", second)
            self.assertEqual((output / "selection.json").read_bytes(), snapshot)
            self.assertEqual(json.loads(snapshot)["selected_runs"]["qwen"]["attempt"], first)
            self.assertEqual(json.loads((output / "status.json").read_text())["status"], "complete")
            self.assertEqual(evaluator.call_args.args[1], output / "suite.json")
            evaluator.side_effect = RuntimeError("evaluation failed")
            second_path = Path(self.exp.registry()["runs"]["qwen"][second]["path"])
            write_json(second_path / "run_config.json", {})
            write_json(second_path / "split_manifest.json", {})
            with self.assertRaises(RuntimeError):
                self.exp.evaluate(["qwen"], "cpu")
            statuses = [json.loads(p.read_text())["status"] for p in (self.exp.path / "evaluations").glob("*/status.json")]
            self.assertCountEqual(statuses, ["complete", "failed"])
            self.assertEqual((output / "selection.json").read_bytes(), snapshot)

    def test_relocated_paths_are_read_only_views(self):
        import os

        from src.experiments import SOURCE_ROOT_ENV, relocate

        recorded = {"path": "/old/llm_flow/experiments/x/runs/qwen", "id": "Qwen/Qwen2.5-0.5B",
                    "nested": ["/old/llm_flow", "/old/llm_flow_other/a"]}
        self.assertEqual(relocate(recorded, "/old/llm_flow", "/new/root"),
                         {"path": "/new/root/experiments/x/runs/qwen", "id": "Qwen/Qwen2.5-0.5B",
                          "nested": ["/new/root", "/old/llm_flow_other/a"]})
        with patch.object(self.exp, "validate_run"):
            attempt = self.exp.reserve("qwen", {})
        raw = (self.exp.path / "registry.json").read_bytes()
        source = str(self.exp.path.parent)
        with patch.dict(os.environ, {SOURCE_ROOT_ENV: source}):
            moved = self.exp.registry()["runs"]["qwen"][attempt]["path"]
            self.assertFalse(moved.startswith(source + "/"))
            self.assertTrue(self.exp.definition()["data"]["sample"].endswith("financial_test/data/sample.json"))
            with patch.object(self.exp, "validate_run"), self.assertRaisesRegex(ValueError, SOURCE_ROOT_ENV):
                self.exp.finish("qwen", attempt, "complete")
        self.assertEqual((self.exp.path / "registry.json").read_bytes(), raw)

    def test_evaluation_dtype_is_forwarded_and_recorded(self):
        from src.experiments import write_json

        suite = self.exp.path / "suite"
        write_json(suite / "suite.json", {"documents": [], "questions": []})
        write_json(suite / "freeze.json", {"suite_sha256": "frozen"})
        with patch.object(self.exp, "validate_run"), patch.object(
            self.exp, "prepared", return_value={"sample_sha256": "sample", "suite_sha256": "frozen"}
        ), patch("src.experiments.load_runs", return_value=([], set())), patch(
            "src.experiments.audit_suite"
        ), patch("src.experiments.evaluate_runs") as evaluator:
            attempt = self.exp.reserve("qwen", {})
            self.exp.finish("qwen", attempt, "complete")
            path = Path(self.exp.registry()["runs"]["qwen"][attempt]["path"])
            write_json(path / "run_config.json", {})
            write_json(path / "split_manifest.json", {})
            output = self.exp.evaluate(["qwen"], "cpu", dtype="float32")
            self.assertEqual(evaluator.call_args.kwargs["dtype"], "float32")
            self.assertEqual(json.loads((output / "selection.json").read_text())["dtype"], "float32")

    def test_locks_and_path_traversal(self):
        from src.experiments import exclusive

        with self.assertRaises(ValueError):
            Experiment("../escape")
        with exclusive(self.exp.path / ".registry.lock"), self.assertRaises(ValueError):
            self.exp.reserve("qwen", {})

    def test_preparation_and_training_use_experiment_owned_paths(self):
        config = self.exp.definition()["models"]["qwen"]
        self.assertEqual(config["sample"], str(self.exp.path / "data/sample.json"))
        self.assertEqual(config["output_dir"], str(self.exp.path / "runs/qwen"))
        with patch.object(self.exp, "prepared"), patch.object(self.exp, "validate_run"), patch.object(
            self.exp, "execute"
        ) as execute:
            attempt = self.exp.train("qwen", "cpu", 2, 1, 2, 2)
            self.assertEqual(execute.call_args.args[1], 2)
            entry = self.exp.registry()["runs"]["qwen"][attempt]
            resolved = json.loads(Path(entry["config_path"]).read_text())
            self.assertEqual(resolved["run_name"], attempt)
            self.assertEqual(resolved["max_steps"], 2)
            self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], attempt)

    def test_real_scratch_prepare_train_and_evaluate(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from src.experiments import write_json
        from ui.financial_results import load_results

        experiment = Experiment("integration", directory=Path(self.tmp.name) / "integration")
        experiment.create("small", ["scratch"])
        raw = Path(self.tmp.name) / "raw"
        raw.mkdir()
        pq.write_table(pa.Table.from_pylist([
            {"source": f"Company {i} reported $12 million of revenue during the financial year. " * 2}
            for i in range(31)
        ]), raw / "part.parquet")
        definition = experiment.definition()
        definition["data"].update(parquet_dir=str(raw), sample_docs=10, max_scanned_rows=31,
                                  shuffle_buffer=3, eval_fraction=0.1)
        definition["suite"].update(parquet_dir=str(raw), documents=1, questions=1, scan_rows=31)
        definition["models"]["scratch"].update(
            steps=2, batch_size=1, checkpoint_every=1, final_eval_iters=1,
            set=["context_length=512", "t_context_length=8", "n_embed=16", "n_head=2", "n_blocks=1", "t_eval_iters=1"])
        write_json(experiment.path / "experiment.json", definition)
        experiment.prepare()
        attempt = experiment.train("scratch", "cpu", steps=2)
        self.assertEqual(experiment.registry()["selected_runs"]["scratch"], attempt)
        run = Path(experiment.selections()["scratch"]["path"])
        self.assertTrue((run / "model/model.pt").is_file())
        self.assertTrue((run / "model/initial_model.pt").is_file())
        self.assertEqual(len(experiment.rank_runs("scratch")["groups"]), 1)
        output = experiment.evaluate(device="cpu")
        self.assertTrue((output / "selection.json").is_file())
        data = load_results(output / "results")
        self.assertEqual(data.issues, [])
        self.assertEqual(len(data.rows), 2)
        self.assertEqual(data.rows[0]["baseline_kind"], "random_initialization")
        self.assertEqual(data.rows[0]["peak_allocated_gib"], None)
        frozen = (experiment.path / "prepared.json").read_bytes()
        with self.assertRaises(ValueError):
            experiment.prepare()
        self.assertEqual((experiment.path / "prepared.json").read_bytes(), frozen)


if __name__ == "__main__":
    unittest.main()

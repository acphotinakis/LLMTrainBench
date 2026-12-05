import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments import Experiment, write_json


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exp = Experiment("retention", directory=Path(self.tmp.name) / "retention")
        self.exp.create("small", ["qwen"])
        root = patch("src.experiments.ROOT", Path(self.tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.validation = patch.object(self.exp, "validate_run")
        self.validation.start()
        self.addCleanup(self.validation.stop)

    def attempt(self, loss, seed=42):
        attempt = self.exp.reserve("qwen", {})
        path = Path(self.exp.registry()["runs"]["qwen"][attempt]["path"])
        write_json(path / "run_status.json", {"status": "complete"})
        write_json(path / "run_config.json", {
            "MODEL_ID": "Qwen/Qwen2.5-1.5B", "model_sha": "a" * 40,
            "shared_sample_sha256": "sample", "BLOCK_SIZE": 512,
            "compute_dtype": "float32", "quantization": "none",
            "args": {"seed": seed},
        })
        write_json(path / "data_stats.json", {"eval_blocks_used": 16})
        write_json(path / "metrics.json", {"adapted": {"eval_loss": loss}})
        (path / "weights.bin").write_bytes(b"weights")
        self.exp.finish("qwen", attempt, "complete")
        return attempt, path

    def test_select_best_validation_not_latest(self):
        first, _ = self.attempt(3)
        best, _ = self.attempt(1)
        self.attempt(2)
        self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], first)
        self.assertEqual(self.exp.select_best("qwen"), best)
        self.assertEqual(self.exp.registry()["selected_runs"]["qwen"], best)

    def test_top_three_plus_selected_and_evaluated_are_protected(self):
        attempts = [self.attempt(loss) for loss in [8, 7, 6, 5, 4, 3, 2]]
        referenced, referenced_path = attempts[1]
        write_json(self.exp.path / "evaluations/eval_old/selection.json", {
            "selected_runs": {"qwen": {"attempt": referenced, "path": str(referenced_path)}}})
        plan = self.exp.prune("qwen")
        self.assertEqual(len(plan["delete"]), 2)
        self.assertIn(attempts[0][0], plan["protected"])
        self.assertIn(referenced, plan["protected"])
        self.assertTrue(all(path.exists() for _, path in attempts))
        self.exp.prune("qwen", apply=True, plan_id=plan["plan_id"])
        for attempt in plan["delete"]:
            entry = self.exp.registry()["runs"]["qwen"][attempt]
            self.assertEqual(entry["status"], "pruned")
            self.assertIn("validation", entry)
            self.assertFalse(Path(entry["path"]).exists())
        self.assertTrue(referenced_path.exists())

    def test_protocols_not_mixed_and_missing_metrics_kept(self):
        self.attempt(1)
        self.attempt(2, seed=43)
        unknown, path = self.attempt(3)
        (path / "metrics.json").unlink()
        self.assertEqual(len(self.exp.rank_runs("qwen")["groups"]), 2)
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.exp.select_best("qwen")
        plan = self.exp.prune("qwen")
        self.assertEqual(plan["delete"], [])
        self.assertIn(unknown, plan["unranked"])

    def test_stale_plan_and_apply_without_preview_rejected(self):
        for loss in [5, 4, 3, 2, 1]:
            self.attempt(loss)
        plan = self.exp.prune("qwen")
        self.exp.select_best("qwen")
        with self.assertRaises(ValueError):
            self.exp.prune("qwen", apply=True, plan_id=plan["plan_id"])
        with self.assertRaises(ValueError):
            self.exp.prune("qwen", apply=True)
        self.assertTrue(all(Path(a["path"]).exists() for a in self.exp.registry()["runs"]["qwen"].values()))

    def test_external_runs_never_deleted_and_invalid_loss_unranked(self):
        attempt, path = self.attempt(3)
        registry = self.exp.registry()
        registry["runs"]["qwen"][attempt]["path"] = str(Path(self.tmp.name) / "external")
        write_json(self.exp.path / "registry.json", registry)
        plan = self.exp.prune("qwen")
        self.assertIn(attempt, plan["protected"])
        self.assertTrue(path.exists())
        attempt, path = self.attempt(4)
        (path / "metrics.json").write_text('{"adapted":{"eval_loss":NaN}}')
        self.assertIn(attempt, self.exp.prune("qwen")["unranked"])

    def test_scratch_validation_repeats_without_changing_training_rng(self):
        import numpy as np

        from scripts.train_scratch import estimate_loss

        initial = np.random.get_state()
        try:
            np.random.seed(123)
            state = np.random.get_state()
            expected = np.random.rand()
            np.random.set_state(state)
            with patch("scripts.train_scratch._estimate_loss", side_effect=lambda *a: {"dev": np.random.rand()}):
                first = estimate_loss(None, {}, 1)
                self.assertEqual(np.random.rand(), expected)
                np.random.rand(10)
                self.assertEqual(estimate_loss(None, {}, 1), first)
        finally:
            np.random.set_state(initial)

    def test_running_attempt_and_unreadable_references_fail_closed(self):
        for loss in [5, 4, 3, 2, 1]:
            self.attempt(loss)
        running = self.exp.reserve("qwen", {})
        self.assertIn(running, self.exp.prune("qwen")["protected"])
        broken = self.exp.path / "evaluations/broken/selection.json"
        broken.parent.mkdir(parents=True)
        broken.write_text("invalid JSON")
        with self.assertRaises(ValueError):
            self.exp.prune("qwen")
        self.assertTrue(all(Path(a["path"]).exists() for a in self.exp.registry()["runs"]["qwen"].values()
                            if a["status"] == "complete"))

    def test_cross_experiment_selection_protects_weights(self):
        attempts = [self.attempt(loss) for loss in [6, 5, 4, 3, 2, 1]]
        write_json(Path(self.tmp.name) / "experiments/other/registry.json", {
            "selected_runs": {"qwen": "imported"},
            "runs": {"qwen": {"imported": {"path": str(attempts[1][1])}}},
        })
        self.assertIn(attempts[1][0], self.exp.prune("qwen")["protected"])

    def test_symlinked_owned_run_is_never_deleted(self):
        attempts = [self.attempt(loss) for loss in [6, 5, 4, 3, 2, 1]]
        candidate, path = attempts[1]
        moved = Path(self.tmp.name) / "outside"
        path.rename(moved)
        path.symlink_to(moved, target_is_directory=True)
        plan = self.exp.prune("qwen")
        self.assertIn(candidate, plan["protected"])
        self.assertNotIn(candidate, plan["delete"])
        self.assertTrue((moved / "weights.bin").is_file())


if __name__ == "__main__":
    unittest.main()

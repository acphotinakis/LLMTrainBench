import json
import tempfile
import unittest
from pathlib import Path

from src.financial_eval import (
    aggregate_bpb,
    audit_suite,
    build_suite,
    canonical_answer,
    load_runs,
    make_tasks,
    normalized_hash,
    score_answer,
    suite_digest,
)


class FinancialEvaluationTests(unittest.TestCase):
    def test_byte_weighting_and_reference_validation(self):
        import math

        self.assertAlmostEqual(aggregate_bpb([(-2 * math.log(2), 2),
                                              (-4 * math.log(2), 4)]), 1.0)
        suite = build_suite([{"source": "Revenue amounted to $10 million. " * 4}],
                            set(), "revision", 1, 1)
        suite["questions"][0]["answers"] = ["$99 million"]
        with self.assertRaises(ValueError):
            audit_suite(suite, set())

    def test_task_definitions_preserve_documents_and_custom_scoring(self):
        import sys
        from types import ModuleType
        from unittest.mock import patch

        module = ModuleType("lm_eval.api.task")
        module.ConfigurableTask = lambda config: config
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
            "lm_eval": ModuleType("lm_eval"), "lm_eval.api": ModuleType("lm_eval.api"),
            "lm_eval.api.task": module,
        }):
            suite = build_suite([{"source": "Revenue amounted to $10 million. " * 4}],
                                set(), "revision", 1, 1)
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps(suite))
            prose, qa = make_tasks(path)
            self.assertEqual(prose["output_type"], "loglikelihood_rolling")
            self.assertEqual(qa["output_type"], "generate_until")
            question = suite["questions"][0]
            self.assertIn(question["context"], qa["doc_to_text"](question))
            self.assertEqual(qa["process_results"](question, ["$10,000,000"]),
                             {"acc": 1.0, "normalized_amount_accuracy": 1, "format_compliance": 1})
            self.assertEqual(qa["process_results"](question, ["$10"]),
                             {"acc": 0.0, "normalized_amount_accuracy": 0, "format_compliance": 1})
            self.assertEqual(len((Path(tmp) / "financial_text.jsonl").read_text().splitlines()), 1)

    def test_numeric_answers_require_units_and_entire_response(self):
        self.assertEqual(canonical_answer("$1 million"), canonical_answer("$1,000,000"))
        self.assertEqual(score_answer("25%", ["25 %"]), 1.0)
        self.assertEqual(score_answer("25", ["25%"]), 0.0)
        self.assertEqual(score_answer("The answer is $25", ["$25"]), 0.0)
        self.assertEqual(score_answer("$25 billion", ["$25 million"]), 0.0)

    def test_sampling_excludes_normalized_training_documents(self):
        excluded = "Revenue was $100 million in the year. " * 4
        rows = [{"source": excluded, "index": 0}]
        rows += [{"source": f"Company {i} reported revenue of ${i + 1} million. " * 4,
                  "index": i + 1} for i in range(6)]
        suite = build_suite(rows, {normalized_hash(excluded)}, "revision", 3, 2)
        self.assertEqual(len(suite["documents"]), 3)
        self.assertEqual(len(suite["questions"]), 2)
        audit_suite(suite, {normalized_hash(excluded)})
        self.assertEqual(suite_digest(suite), suite_digest(json.loads(json.dumps(suite))))
        suite["questions"][0]["context"] = "changed"
        with self.assertRaises(ValueError):
            audit_suite(suite, set())

    def test_refuses_insufficient_data_or_new_overlap(self):
        rows = [{"source": "A company reported $12 million in sales. " * 4}]
        with self.assertRaises(ValueError):
            build_suite(rows, set(), "revision", 2, 1)
        suite = build_suite(rows, set(), "revision", 1, 1)
        with self.assertRaises(ValueError):
            audit_suite(suite, {suite["documents"][0]["document_sha256"]})

    def test_sources_filter_and_balance_suite(self):
        def rows(label, n):
            return [{"source": f"{label} filing {i} reported revenue of ${i + 1} million. " * 4,
                     "dataset": label, "index": i} for i in range(n)]
        # General-English rows come first, as in the shard order that produced the old suite.
        stream = rows("high_quality_english_sentences", 50) + rows("10k", 10) + rows("bloomberg_financial_news", 10)
        suite = build_suite(stream, set(), "revision", 4, 2, sources=["bloomberg_financial_news", "10k"])
        labels = [doc["source_label"] for doc in suite["documents"]]
        self.assertEqual(sorted(labels), ["10k", "10k", "bloomberg_financial_news", "bloomberg_financial_news"])
        by_id = {doc["id"]: doc["source_label"] for doc in suite["documents"]}
        self.assertEqual(sorted(by_id[q["document_id"]] for q in suite["questions"]),
                         ["10k", "bloomberg_financial_news"])
        self.assertEqual(suite["sources"], ["10k", "bloomberg_financial_news"])
        suite["documents"][0]["source_label"] = "high_quality_english_sentences"
        with self.assertRaises(ValueError):
            audit_suite(suite, set())
        with self.assertRaises(ValueError):
            build_suite(rows("10k", 10), set(), "revision", 4, 2, sources=["10k", "bloomberg_financial_news"])

    def test_suite_without_sources_is_unchanged(self):
        stream = [{"source": f"Firm {i} reported revenue of ${i + 1} million. " * 4,
                   "dataset": "high_quality_english_sentences", "index": i} for i in range(5)]
        suite = build_suite(stream, set(), "revision", 3, 2)
        self.assertNotIn("sources", suite)
        self.assertEqual([doc["id"] for doc in suite["documents"]],
                         ["financial_0000", "financial_0001", "financial_0002"])

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "requires torch")
    def test_evaluation_dtype_override(self):
        import torch

        from src.financial_eval import resolve_eval_dtype

        self.assertIs(resolve_eval_dtype("auto", torch.bfloat16), torch.bfloat16)
        self.assertIs(resolve_eval_dtype("float32", torch.bfloat16), torch.float32)
        with self.assertRaises(ValueError):
            resolve_eval_dtype("float16", torch.float32)

    def test_run_loader_requires_manifest_and_saved_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter"
            adapter.mkdir()
            config = {"MODEL_ID": "example/base", "model_sha": "a" * 40,
                      "DATASET_ID": "example/data", "dataset_sha": "b" * 40,
                      "MAX_DOC_CHARS": 32768}
            (root / "run_config.json").write_text(json.dumps(config))
            (root / "split_manifest.json").write_text(json.dumps(
                {"train": [{"sha256": "c" * 64}], "eval": []}))
            with self.assertRaises(ValueError):
                load_runs({"test": root})
            (adapter / "adapter_config.json").write_text(json.dumps(
                {"base_model_name_or_path": "example/base"}))
            (adapter / "adapter_model.safetensors").write_bytes(b"test")
            (adapter / "tokenizer_config.json").write_text("{}")
            runs, excluded = load_runs({"test": root})
            self.assertEqual(excluded, {"c" * 64})
            self.assertEqual(runs[0]["model_sha"], "a" * 40)
            self.assertEqual(runs[0]['selected_checkpoint']['choice'], 'final')
            with self.assertRaisesRegex(ValueError, 'no recorded validation-best'):
                load_runs({'test': root}, checkpoint='best')
            (adapter / "adapter_config.json").write_text(json.dumps(
                {"base_model_name_or_path": "wrong/base"}))
            with self.assertRaises(ValueError):
                load_runs({"test": root})


if __name__ == "__main__":
    unittest.main()

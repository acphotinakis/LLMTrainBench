import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_suite import freeze_suite, local_parquet_rows, main
from src.financial_eval import normalized_hash, suite_digest


class SuiteCliTests(unittest.TestCase):
    def test_bootstrap_before_training(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            text = "A previously unseen firm reported $12 million in revenue during the financial year. " * 2
            pq.write_table(pa.Table.from_pylist([{"source": text}]), raw / "part.parquet")
            destination = Path(tmp) / "suite"
            main(["--bootstrap", "--parquet-dir", str(raw), "--output-dir", str(destination),
                  "--documents", "1", "--questions", "1"])
            self.assertTrue((destination / "freeze.json").is_file())

    def test_local_parquet_revision_checked(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "part.parquet"
            pq.write_table(pa.Table.from_pylist([{"source": "financial text"}]), shard)
            revision = suite_digest([{"name": shard.name, "size": shard.stat().st_size}])
            self.assertEqual(next(iter(local_parquet_rows(tmp, revision)))["source"], "financial text")
            with self.assertRaises(ValueError):
                local_parquet_rows(tmp, "wrong")

    def test_freeze_reuse_and_refuse_changes(self):
        text = "A held-out company reported $12 million in revenue during the financial year. " * 2
        rows = [{"source": text}]
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "pilot"
            path = freeze_suite(rows, set(), "revision", destination, 1, 1)
            self.assertTrue((destination / "freeze.json").is_file())
            self.assertEqual(freeze_suite((), set(), "revision", destination, 1, 1), path)
            with self.assertRaises(ValueError):
                freeze_suite((), {normalized_hash(text)}, "revision", destination, 1, 1)
            with self.assertRaises(ValueError):
                freeze_suite((), set(), "other", destination, 1, 1)
            suite = json.loads(path.read_text())
            suite["purpose"] = "changed"
            path.write_text(json.dumps(suite))
            with self.assertRaises(ValueError):
                freeze_suite((), set(), "revision", destination, 1, 1)

    def test_sources_flag_filters_bootstrap_suite(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            general = "A charity built a community garden for $12 million over three summers. " * 2
            filing = "The registrant reported $45 million of operating income for the fiscal year. " * 2
            pq.write_table(pa.Table.from_pylist([{"source": general, "dataset": "high_quality_english_sentences"},
                                                 {"source": filing, "dataset": "10k"}]), raw / "part.parquet")
            destination = Path(tmp) / "suite"
            main(["--bootstrap", "--parquet-dir", str(raw), "--output-dir", str(destination),
                  "--documents", "1", "--questions", "1", "--sources", "10k"])
            suite = json.loads((destination / "suite.json").read_text())
            self.assertEqual([doc["source_label"] for doc in suite["documents"]], ["10k"])
            with self.assertRaises(ValueError):
                freeze_suite((), set(), suite["dataset_sha"], destination, 1, 1)

    def test_insufficient_unseen_data_leaves_no_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "pilot"
            with self.assertRaises(ValueError):
                freeze_suite([], set(), "revision", destination, 1, 1)
            self.assertFalse(destination.exists())

    def test_config_file_sets_defaults_and_allows_cli_override(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            text = "A previously unseen firm reported $12 million in revenue during the financial year. " * 2
            pq.write_table(pa.Table.from_pylist([{"source": text}]), raw / "part.parquet")
            destination = root / "suite"
            cfg = root / "suite_cfg.json"
            cfg.write_text(json.dumps({
                "bootstrap": True,
                "parquet_dir": str(raw),
                "output_dir": str(destination),
                "documents": 5,
                "questions": 5,
                "scan_rows": 100,
            }))
            main(["--config", str(cfg), "--documents", "1", "--questions", "1"])
            suite = json.loads((destination / "suite.json").read_text())
            self.assertEqual(len(suite["documents"]), 1)
            self.assertEqual(len(suite["questions"]), 1)


if __name__ == "__main__":
    unittest.main()

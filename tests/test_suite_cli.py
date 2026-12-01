import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_financial_suite import freeze_suite, local_parquet_rows
from src.financial_eval import normalized_hash, suite_digest


class SuiteCliTests(unittest.TestCase):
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

    def test_insufficient_unseen_data_leaves_no_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "pilot"
            with self.assertRaises(ValueError):
                freeze_suite([], set(), "revision", destination, 1, 1)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()

import unittest

from src.training_performance import PerformanceReport


class PerformanceTests(unittest.TestCase):
    def test_actual_tokens_and_training_time_exclude_evaluation(self):
        report = PerformanceReport("cpu", 8)
        report.begin(100, 0)
        report.end(116, 8192)
        report.begin(200, 8192)
        report.end(216, 16384)
        record = report.record(2, 100, 220)
        self.assertEqual(record["perf_step_seconds"], 16)
        self.assertEqual(record["perf_train_tokens_per_second"], 512)
        self.assertEqual(record["perf_elapsed_seconds"], 120)
        self.assertIsNone(record["perf_gpu_tensor_gib"])
        self.assertIn("effective_batch=8", report.format(record))
        self.assertIn("GPU tensors=N/A", report.format(record))
        report.begin(221, 16384)
        report.end(225, 18432)
        self.assertEqual(report.record(3, 100, 225)["perf_train_tokens_per_second"], 512)


if __name__ == "__main__":
    unittest.main()

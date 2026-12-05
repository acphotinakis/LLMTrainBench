import unittest
from unittest.mock import patch

from scripts.train_scratch import get_device_report


class DiagnosticsTests(unittest.TestCase):
    def test_mps_reports_apple_gpu(self):
        with patch('torch.cuda.is_available', return_value=False):
            output = get_device_report('mps')
        self.assertIn('Apple GPU', output)
        self.assertNotIn('running without CUDA', output)

    def test_cpu_on_cuda_host_does_not_claim_gpu_execution(self):
        with patch('torch.cuda.is_available', return_value=True):
            output = get_device_report('cpu')
        self.assertIn('CPU', output)
        self.assertNotIn('GPU name:', output)


if __name__ == '__main__':
    unittest.main()

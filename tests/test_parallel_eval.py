import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ParallelEvalTests(unittest.TestCase):
    def test_named_experiment_snapshot_lock_serializes_parallel_workers(self):
        code = '''
import sys, time
from pathlib import Path
import src.experiments as experiments
experiments.ROOT = Path(sys.argv[1])
with experiments.preservation_lock():
    with (experiments.ROOT / "events").open("a") as stream:
        stream.write("start\\n")
    time.sleep(0.1)
    with (experiments.ROOT / "events").open("a") as stream:
        stream.write("end\\n")
'''
        with tempfile.TemporaryDirectory() as tmp:
            workers = [subprocess.Popen([sys.executable, '-c', code, tmp], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                       for _ in range(3)]
            for worker in workers:
                _, error = worker.communicate(timeout=15)
                self.assertEqual(worker.returncode, 0, error.decode())
            self.assertEqual((Path(tmp) / 'events').read_text().splitlines(), ['start', 'end'] * 3)

    def test_propagates_failure_from_each_worker_and_waits_for_all(self):
        for failure in ('0', '1', '2', 'none'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                worker = path / 'worker.py'
                worker.write_text(
                    'import os, sys, time\nfrom pathlib import Path\n'
                    'gpu = os.environ["CUDA_VISIBLE_DEVICES"]\n'
                    'time.sleep(0.02)\n'
                    'Path(__file__).with_name("done_" + gpu).touch()\n'
                    f'sys.exit(1 if gpu == {failure!r} else 0)\n'
                )
                result = subprocess.run(['make', '-s', 'eval-parallel', f'UV_EVAL={sys.executable} {worker}'],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode == 0, failure == 'none', result.stderr)
                self.assertEqual(len(list(path.glob('done_*'))), 3)


if __name__ == '__main__':
    unittest.main()

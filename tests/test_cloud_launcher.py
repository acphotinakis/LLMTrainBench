import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class CloudLauncherTests(unittest.TestCase):
    def launch(self, resume=False, fail=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1] / 'scripts/train_cloud_models.sh',
                            root / 'scripts/train_cloud_models.sh')
            fake = root / 'uv'
            fake.write_text('#!/usr/bin/env python3\nimport json, os, sys\n'
                            'with open(os.environ["CALLS"], "a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                            'sys.exit(7 if os.environ.get("FAIL_INIT") and "init" in sys.argv else 0)\n')
            fake.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                       CALLS=str(root / 'calls'))
            if fail:
                env['FAIL_INIT'] = '1'
            result = subprocess.run(['bash', str(root / 'scripts/train_cloud_models.sh'),
                                     *(['--resume'] if resume else [])], env=env,
                                    capture_output=True, text=True, check=False)
            calls = [json.loads(line) for line in (root / 'calls').read_text().splitlines()]
            return result, calls, len(list((root / 'logs').glob('*.log')))

    def test_preparation_order_and_all_training_commands(self):
        result, calls, logs = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [call[6] for call in calls]
        self.assertEqual(commands, ['init'] * 3 + ['freeze'] * 3 + ['prepare'] * 3 + ['train'] * 15)
        self.assertEqual(logs, 15)
        for call in calls[9:]:
            self.assertEqual(call[call.index('--nproc') + 1], '10')
            scratch = call[call.index('--model') + 1] == 'scratch'
            self.assertEqual(call[call.index('--batch-size') + 1], '8' if scratch else '2')
            self.assertEqual(call[call.index('--grad-accum') + 1], '1')
            self.assertEqual('--steps' in call, scratch)
            self.assertNotIn('--resume-pending', call)

    def test_resume_applies_to_all_training_jobs(self):
        result, calls, _ = self.launch(resume=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all('--resume-pending' in call for call in calls[9:]))

    def test_preparation_failure_stops_launcher(self):
        result, calls, _ = self.launch(fail=True)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(len(calls), 1)

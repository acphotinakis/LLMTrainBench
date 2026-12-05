import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments import Experiment, read, write_json


class ExperimentResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exp = Experiment('resume_test', directory=Path(self.tmp.name) / 'resume_test')
        self.exp.create('small', ['scratch', 'qwen'])

    def test_scratch_options_are_forwarded(self):
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'execute'):
            attempt = self.exp.train('scratch', 'cpu', 1000, 8, 1, 1,
                                     eval_every=100, checkpoint_every=100, final_eval_iters=20, eval_iters=20)
        cfg = read(self.exp.registry()['runs']['scratch'][attempt]['config_path'])
        self.assertEqual(cfg['eval_every'], 100)
        self.assertEqual(cfg['checkpoint_every'], 100)
        self.assertEqual(cfg['final_eval_iters'], 20)
        self.assertIn('t_eval_iters=20', cfg['set'])

    def test_resume_preserves_attempt_and_skip_completed(self):
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'execute'):
            attempt = self.exp.train('qwen', 'cpu', 2, 1, 1)
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'execute') as execute:
            self.assertEqual(self.exp.train('qwen', 'cpu', 2, 1, 1, resume_pending=True), attempt)
            execute.assert_not_called()
        registry = self.exp.registry()
        registry['runs']['qwen'][attempt]['status'] = 'failed'
        write_json(self.exp.path / 'registry.json', registry)
        checkpoint = Path(registry['runs']['qwen'][attempt]['path']) / 'checkpoints/checkpoint-1'
        checkpoint.mkdir(parents=True)
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'checkpoint', return_value=checkpoint), patch.object(self.exp, 'execute') as execute:
            resumed = self.exp.train('qwen', 'cpu', 2, 1, 1, resume_pending=True)
            self.assertEqual(resumed, attempt)
            self.assertEqual(len(self.exp.registry()['runs']['qwen']), 1)
            self.assertIn('--resume', execute.call_args.args[0])
            self.assertIn(str(checkpoint), execute.call_args.args[0])

    def test_resume_rejects_gpu_and_batch_changes(self):
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'execute'):
            self.exp.train('qwen', 'cpu', 2, 1, 1)
        with patch.object(self.exp, 'prepared'), self.assertRaises(ValueError):
            self.exp.train('qwen', 'cpu', 2, 2, 1, resume_pending=True)
        with patch.object(self.exp, 'prepared'), self.assertRaises(ValueError):
            self.exp.train('qwen', 'cpu', 2, 1, 1, nproc=2, resume_pending=True)

    def test_checkpoint_chooser_skips_partial_and_corrupt_peft_saves(self):
        import torch
        from safetensors.torch import save_file

        root = self.exp.path / 'runs/qwen/attempt_001'
        checkpoint = root / 'checkpoints/checkpoint-1'
        checkpoint.mkdir(parents=True)
        write_json(checkpoint / 'trainer_state.json', {'global_step': 1})
        write_json(checkpoint / 'adapter_config.json', {})
        write_json(checkpoint / 'token_counts.json', {'training_input_tokens': 64, 'supervised_targets': 60,
                                                    'evaluation_input_tokens': 8, 'optimizer_steps': 1})
        for filename in ['optimizer.pt', 'scheduler.pt', 'rng_state.pth']:
            torch.save({}, checkpoint / filename)
        save_file({'adapter': torch.zeros(1)}, checkpoint / 'adapter_model.safetensors')
        partial = root / 'checkpoints/checkpoint-2'
        partial.mkdir()
        write_json(partial / 'trainer_state.json', {'global_step': 2})
        self.assertEqual(self.exp.checkpoint('qwen', {'path': str(root)}), checkpoint)
        (checkpoint / 'adapter_model.safetensors').write_bytes(b'corrupt')
        self.assertIsNone(self.exp.checkpoint('qwen', {'path': str(root)}))

    def test_evaluated_attempt_cannot_be_mutated_by_resume(self):
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'validate_run'), patch.object(self.exp, 'execute'):
            attempt = self.exp.train('qwen', 'cpu', 2, 1, 1)
        registry = self.exp.registry()
        registry['runs']['qwen'][attempt]['status'] = 'failed'
        write_json(self.exp.path / 'registry.json', registry)
        write_json(self.exp.path / 'evaluations/previous/selection.json', {
            'selected_runs': {'qwen': {'attempt': attempt, 'path': registry['runs']['qwen'][attempt]['path']}}})
        with patch.object(self.exp, 'prepared'), self.assertRaisesRegex(ValueError, 'evaluation'):
            self.exp.train('qwen', 'cpu', 2, 1, 1, resume_pending=True)

    def test_active_training_lease_blocks_duplicate_resume(self):
        from src.experiments import training_lease

        with training_lease(self.exp.path / '.training_qwen.lock'), patch.object(self.exp, 'prepared'), self.assertRaisesRegex(ValueError, 'active training'):
            self.exp.train('qwen', 'cpu', 2, 1, 1, resume_pending=True)
        self.assertFalse(self.exp.registry()['runs']['qwen'])

    def test_reuse_audits_newly_available_holdouts(self):
        from src.financial_eval import build_suite, suite_digest
        from src.training_data import create_sample

        rows = [{'source': f'Reuse audit company {i} reported $12 million in revenue. ' * 3} for i in range(20)]
        path = Path(self.exp.definition()['data']['sample'])
        sample = create_sample(rows, path, count=10)
        write_json(self.exp.path / 'prepared.json', {})
        new_suite = build_suite([{'source': sample['documents'][0]['text']}], set(), 'revision', 1, 1)
        suite_path = self.exp.path / 'other/suite.json'
        write_json(suite_path, new_suite)
        write_json(suite_path.parent / 'freeze.json', {'suite_sha256': suite_digest(new_suite)})
        with patch.object(self.exp, 'prepared'), patch.object(self.exp, 'suite_sources', return_value=[suite_path]), self.assertRaisesRegex(ValueError, 'overlaps'):
            self.exp.ensure_prepared()

    def test_smoke_batch_end_to_end_and_restart(self):
        import json
        import subprocess

        import pyarrow as pa
        import pyarrow.parquet as pq

        from scripts.batch_experiments import parse_args, run_batch

        raw = Path(self.tmp.name) / 'raw'
        raw.mkdir()
        pq.write_table(pa.Table.from_pylist([
            {'source': f'Batch smoke company {i} reported $12 million in annual revenue. ' * 3}
            for i in range(50)
        ]), raw / 'part.parquet')
        prefix = 'batch_test'
        directory = Path(self.tmp.name) / 'experiments/batch_test_small_v1'
        options = ['--experiment-prefix', prefix, '--sizes', 'small', '--models', 'scratch',
                   '--device', 'cpu', '--smoke', '--parquet-dir', str(raw)]

        def local_experiment(name):
            return Experiment(name, directory=directory)

        def execute(argv, **kwargs):
            from scripts.experiment import main
            with patch('scripts.experiment.Experiment', side_effect=local_experiment):
                main(argv[3:])
            return subprocess.CompletedProcess(argv, 0)

        original = subprocess.run

        def dispatch(argv, **kwargs):
            if len(argv) > 2 and argv[2] == 'scripts/experiment.py':
                return execute(argv, **kwargs)
            return original(argv, **kwargs)

        with patch('scripts.batch_experiments.Experiment', side_effect=local_experiment), patch(
            'scripts.batch_experiments.subprocess.run', side_effect=dispatch
        ):
            run_batch(parse_args(options))
            experiment = local_experiment(directory.name)
            self.assertEqual(len(experiment.registry()['runs']['scratch']), 1)
            run_batch(parse_args([*options, '--resume']))
            self.assertEqual(len(experiment.registry()['runs']['scratch']), 1)

        # Exercise a genuine checkpoint restart, rather than only a completed-run skip.
        registry = experiment.registry()
        entry = registry['runs']['scratch']['attempt_001']
        run = Path(entry['path'])
        registry['runs']['scratch']['attempt_001']['status'] = 'failed'
        write_json(directory / 'registry.json', registry)
        write_json(run / 'run_status.json', {'status': 'failed'})
        (run / 'checkpoints/checkpoint_step_00000001.pt').unlink()
        attempt = experiment.train('scratch', 'cpu', steps=2, batch_size=1, grad_accum=8,
                                   eval_every=2, checkpoint_every=1, final_eval_iters=2, eval_iters=2,
                                   resume_pending=True)
        self.assertEqual(attempt, 'attempt_001')
        self.assertEqual(len(experiment.registry()['runs']['scratch']), 1)
        self.assertEqual(read(run / 'token_counts.json')['training_input_tokens'], 256)
        self.assertEqual(experiment.registry()['runs']['scratch'][attempt]['status'], 'complete')
        with patch('scripts.batch_experiments.Experiment', side_effect=local_experiment), patch(
            'scripts.batch_experiments.subprocess.run', side_effect=dispatch
        ):
            run_batch(parse_args([*options, '--resume', '--evaluate']))
        result = next((directory / 'evaluations').glob('*/results/comparison.json'))
        self.assertEqual(len(json.loads(result.read_text())), 2)
        from ui.financial_results import discover_tests, load_results

        self.assertEqual(load_results(result.parent).issues, [])
        with patch('ui.financial_results.ROOT', Path(self.tmp.name)):
            self.assertIn(result.parent, discover_tests())


if __name__ == '__main__':
    unittest.main()

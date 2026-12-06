import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.financial_eval import build_suite, suite_digest
from src.run_artifacts import write_json
from src.shared_suite import audit_shared_suite
from src.training_data import create_sample
from src.training_evidence import training_summary
from src.validation_checkpoints import ValidationTracker, select_checkpoint


class SharedSuiteEvidenceTests(unittest.TestCase):
    def test_union_audit_checks_other_experiments_validation_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texts = [f'Enterprise {i} reported $10 million of financial revenue. ' * 3 for i in range(8)]
            experiments = []
            for i in range(2):
                path = root / f'sample{i}.json'
                sample = create_sample([{'source': text} for text in texts[i*2:i*2+2]], path,
                                       count=2, eval_fraction=.25, source_id='corpus', source_revision='revision')
                experiments.append(SimpleNamespace(name=str(i),
                    prepared=lambda sample=sample: {'sample_sha256': sample['sample_sha256']},
                    definition=lambda path=path: {'data': {'sample': str(path)}},
                    registry=lambda: {'runs': {}}))
            suite = build_suite([{'source': texts[4]}], set(), 'revision', 1, 1)
            path = root / 'suite/suite.json'
            write_json(path, suite)
            write_json(path.parent / 'freeze.json', {'suite_sha256': suite_digest(suite)})
            audit = audit_shared_suite(path, experiments)
            self.assertEqual(audit['excluded_document_count'], 4)
            self.assertEqual(len(audit['participants']), 2)
            from unittest.mock import patch

            from scripts.build_suite import main as build_shared
            source = root / 'source.jsonl'
            source.write_text(''.join(json.dumps({'source': text}) + '\n' for text in texts))
            by_name = {experiment.name: experiment for experiment in experiments}
            with patch('src.experiments.Experiment', side_effect=lambda name: by_name[name]):
                build_shared(['--experiments', '0', '1', '--source-jsonl', str(source),
                              '--output-dir', str(root / 'new_suite'), '--documents', '2', '--questions', '2'])
            audit_shared_suite(root / 'new_suite/suite.json', experiments)
            from scripts.experiment import main as experiment_cli
            with patch('scripts.experiment.Experiment', side_effect=lambda name: by_name[name]):
                experiment_cli(['audit-suite', '0', '--experiments', '1',
                                '--suite', str(root / 'new_suite/suite.json'),
                                '--output', str(root / 'audit.json')])
            self.assertEqual(len(json.loads((root / 'audit.json').read_text())['participants']), 2)
            sample = json.loads((root / 'sample1.json').read_text())
            heldout = next(d['text'] for d in sample['documents'] if d['split'] == 'eval')
            overlapping = build_suite([{'source': heldout}], set(), 'revision', 1, 1)
            write_json(path, overlapping)
            write_json(path.parent / 'freeze.json', {'suite_sha256': suite_digest(overlapping)})
            with self.assertRaises(ValueError):
                audit_shared_suite(path, experiments)

    def test_audit_includes_saved_manifests_beyond_current_sample(self):
        from src.financial_eval import normalized_hash
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = 'A legacy enterprise reported $7 billion of financial revenue. ' * 3
            sample_path = root / 'sample.json'
            sample = create_sample([{'source': f'Unrelated business {i} had $3 million. ' * 4} for i in range(2)],
                                   sample_path, count=2, eval_fraction=.25,
                                   source_id='corpus', source_revision='revision')
            write_json(root / 'run/split_manifest.json', {'train': [{'sha256': normalized_hash(text)}], 'eval': []})
            experiment = SimpleNamespace(name='extra', prepared=lambda: {'sample_sha256': sample['sample_sha256']},
                definition=lambda: {'data': {'sample': str(sample_path)}},
                registry=lambda: {'runs': {'model': {'attempt': {'status': 'complete', 'path': str(root / 'run')}}}})
            suite = build_suite([{'source': text}], set(), 'revision', 1, 1)
            write_json(root / 'suite.json', suite)
            write_json(root / 'freeze.json', {'suite_sha256': suite_digest(suite)})
            with self.assertRaises(ValueError):
                audit_shared_suite(root / 'suite.json', [experiment])
            write_json(root / 'freeze.json', {'suite_sha256': 'changed'})
            with self.assertRaises(ValueError):
                audit_shared_suite(root / 'suite.json', [experiment])

    def test_best_selection_fixed_protocol_and_no_final_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'model/config.json', {})
            (root / 'model/model.pt').write_bytes(b'final')
            run = {'label': 'scratch', 'kind': 'scratch', 'training_config': {'run_dir': str(root)}}
            with self.assertRaisesRegex(ValueError, 'no recorded'):
                select_checkpoint(run, 'best')
            tracker = ValidationTracker(root, {'method': 'fixed_validation'})
            def save(folder):
                path = folder / 'model.pt'
                path.write_bytes(b'best')
                return path
            self.assertTrue(tracker.consider(2, 10, save, {'training_input_tokens': 100}))
            first = tracker.state['best']['path']
            self.assertFalse(tracker.consider(3, 20, save, {}))
            tracker.finish(root / 'model/model.pt', 20, 3, {})
            selected = select_checkpoint(run.copy(), 'best')
            self.assertEqual(selected['selected_checkpoint']['step'], 10)
            self.assertEqual(Path(selected['checkpoint_file']), (root / first).resolve())
            self.assertEqual(Path(select_checkpoint(run.copy(), 'final')['checkpoint_file']), (root / 'model/model.pt').resolve())
            # Resume checkpoint pruning never visits the separate best directory.
            from scripts.train_scratch import prune_old_checkpoints
            (root / 'checkpoints').mkdir()
            for step in range(3):
                (root / 'checkpoints' / f'checkpoint_step_{step:08d}.pt').write_bytes(b'resume')
            prune_old_checkpoints(str(root / 'checkpoints'), 1)
            self.assertTrue((root / first).exists())
            with self.assertRaisesRegex(ValueError, 'protocol changed'):
                ValidationTracker(root, {'method': 'different'})
            (root / first).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'changed'):
                select_checkpoint(run.copy(), 'best')

    def test_export_measured_counts_and_portable_dashboard(self):
        from ui.financial_results import load_training_runs
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'run_dir': str(root), 'MICRO_BATCH': 2, 'GRAD_ACCUM': 3, 'world_size': 4,
                      'shared_sample_sha256': 'sample', 'args': {'max_steps': 10000, 'learning_rate': .0001, 'lora_r': 8}}
            run = {'label': 'qwen', 'training_config': config}
            missing = training_summary([run])
            self.assertIsNone(missing['runs'][0]['training_input_tokens'])
            self.assertIn('training_input_tokens', missing['runs'][0]['missing_fields'])
            write_json(root / 'token_counts.json', {'training_input_tokens': 240, 'optimizer_steps': 5})
            write_json(root / 'data_stats.json', {'train': {'packed_tokens': 120, 'tokens': 125}})
            write_json(root / 'metrics.json', {'adapted': {'eval_loss': 2}, 'training': {'train_runtime': 10}})
            write_json(root / 'trainer_log.json', [{'step': 5, 'loss': 2, 'eval_loss': 2}])
            exported = training_summary([run])
            entry = exported['runs'][0]
            self.assertEqual(entry['training_input_tokens'], 240)
            self.assertEqual(entry['token_equivalent_epochs'], 2)
            self.assertEqual(entry['effective_batch'], 24)
            portable = json.loads(json.dumps({'training_summary': exported}))
            # Export is authoritative, with no original run directory needed.
            for path in root.iterdir():
                path.unlink()
            summaries, curves = load_training_runs(portable)
            self.assertEqual(summaries[0]['optimizer_steps'], 5)
            self.assertEqual(curves[0]['eval_loss'], 2)

    def test_direct_comparison_groups_require_same_suite_and_protocol(self):
        from ui.financial_results import comparison_groups, direct_comparison_rows
        rows = [{'suite_sha256': 'a', 'protocol_id': 'v2'},
                {'suite_sha256': 'b', 'protocol_id': 'v2'},
                {'suite_sha256': 'a', 'protocol_id': 'v1'}]
        self.assertEqual(len(comparison_groups(rows)), 3)
        self.assertEqual(len(comparison_groups([rows[0], dict(rows[0])])), 1)
        data = SimpleNamespace(rows=[{**rows[0], 'test': 'small', 'qa_accuracy': 0},
                                     {**rows[0], 'test': 'large', 'qa_accuracy': 1}])
        compared = direct_comparison_rows(data)
        self.assertEqual([row['qa_accuracy'] for row in compared], [0, 1])
        data.rows.append(rows[1])
        with self.assertRaises(ValueError):
            direct_comparison_rows(data)

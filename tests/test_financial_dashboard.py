"""Dashboard calculations must preserve the saved evaluation's semantics."""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ui.financial_results import (
    DEFAULT_RUN,
    load_results,
    paired_changes,
    paired_questions,
)


class SavedResultsFixture(unittest.TestCase):
    """Synthetic exports keep viewer tests independent of downloaded experiments."""

    def test_v2_zero_labels_and_protocol_separation(self):
        import pandas as pd

        from ui.financial_dashboard import comparison_chart
        from ui.financial_results import EvaluationResults, aggregate_results

        rows = [{'test': str(i), 'model': 'scratch', 'mode': 'adapted',
                 'model_id': 'scratch', 'dtype': 'float32', 'suite_sha256': 'suite',
                 'protocol_id': protocol, 'qa_accuracy': 0, 'question_count': 1,
                 'document_count': 0, 'seconds': 1, 'peak_allocated_gib': None,
                 **({'normalized_amount_accuracy': 1, 'format_compliance': 0} if i else {})}
                for i, protocol in enumerate(['legacy', 'financial_amount_v2'])]
        pooled = aggregate_results(EvaluationResults(rows, [], [], {}, []))
        self.assertEqual(len(pooled), 2)
        self.assertNotIn('normalized_amount_accuracy', pooled[0])
        self.assertEqual(pooled[1]['normalized_amount_accuracy'], 1)
        spec = comparison_chart(pd.DataFrame(rows), 'qa_accuracy').to_dict()
        self.assertEqual(spec['layer'][1]['mark']['type'], 'text')
        self.assertEqual(spec['layer'][1]['encoding']['text']['format'], '.0%')

    def test_v2_loader_and_paired_table(self):
        from src.qa_protocol import paired_summary
        rows = json.loads((DEFAULT_RUN / 'comparison.json').read_text())
        questions = {}
        for row in rows:
            row['protocol_id'] = 'financial_amount_v2'
            row['normalized_amount_accuracy'] = row['qa_accuracy']
            folder = DEFAULT_RUN / f"{row['model']}_{row['mode']}"
            samples = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
            qa = []
            for sample in samples:
                if sample['task'] == 'financial_qa':
                    sample.update(normalized_amount_accuracy=sample['acc'], format_compliance=1,
                                  error_category='correct' if sample['acc'] else 'wrong_amount')
                    qa.append(sample)
            questions[(row['model'], row['mode'])] = qa
            (folder / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
        (DEFAULT_RUN / 'comparison.json').write_text(json.dumps(rows))
        (DEFAULT_RUN / 'improvement.json').write_text(json.dumps([
            {'model': model, 'qa_paired': paired_summary(questions[(model, 'baseline')], questions[(model, 'adapted')])}
            for model in ['qwen', 'pythia', 'smollm2']]))
        loaded = load_results(DEFAULT_RUN)
        self.assertIn('error_category', loaded.qa[0])
        changes = paired_changes(loaded.rows)
        self.assertIn('acc_ci95_low_pp', changes[0])
        self.assertIn('normalized_amount_accuracy_improved', changes[0])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        rows = []
        for model, baseline, adapted in [('qwen', 5, 13), ('pythia', 8, 5), ('smollm2', 4, 6)]:
            for mode, correct in [('baseline', baseline), ('adapted', adapted)]:
                samples = []
                for index in range(20):
                    text = f'Company {index} reported $12 million in revenue.'
                    samples.append({'task': 'financial_prose', 'doc': {'id': f'p{index}', 'text': text},
                                    'bits_per_byte': [-len(text.encode()) * math.log(2), len(text.encode())]})
                    samples.append({'task': 'financial_qa', 'doc': {'id': f'q{index}', 'context': text,
                                    'question': 'What amount?', 'answers': ['$12 million']},
                                    'filtered_resps': [' $12 million' if index < correct else '$0'],
                                    'acc': int(index < correct)})
                folder = root / f'{model}_{mode}'
                folder.mkdir()
                (folder / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
                rows.append({'model': model, 'model_id': model, 'mode': mode, 'suite_sha256': 'synthetic',
                             'qa_accuracy': correct / 20, 'bits_per_byte': 1.0, 'seconds': 2.0,
                             'peak_allocated_gib': 1.0, 'question_count': 20, 'document_count': 20,
                             'dtype': 'float32'})
        (root / 'comparison.json').write_text(json.dumps(rows))
        (root / 'evaluation_config.json').write_text(json.dumps({'suite_sha256': 'synthetic'}))
        self.enterContext(patch(f'{__name__}.DEFAULT_RUN', root))
        self.enterContext(patch('ui.financial_results.DEFAULT_RUN', root))
        from ui.financial_results import discover_tests

        self.enterContext(patch('ui.financial_results.discover_tests',
                                side_effect=lambda source=None: discover_tests(source) if source else [root]))


class FinancialDashboardTests(SavedResultsFixture):
    def test_saved_run_and_byte_weighted_scores(self):
        data = load_results(DEFAULT_RUN)
        self.assertEqual(len(data.rows), 6)
        self.assertEqual(len(data.qa), 120)
        self.assertEqual(len(data.prose), 120)
        for row in data.rows:
            samples = [s for s in data.prose if (s['model'], s['mode']) == (row['model'], row['mode'])]
            bpb = -sum(s['log_likelihood'] for s in samples) / (sum(s['bytes'] for s in samples) * math.log(2))
            self.assertAlmostEqual(bpb, row['bits_per_byte'])
        changes = {r['model']: r for r in paired_changes(data.rows)}
        self.assertAlmostEqual(changes['qwen']['qa_change_pp'], 40)
        self.assertAlmostEqual(changes['pythia']['qa_change_pp'], -15)
        self.assertEqual(data.issues, [])

    def test_pairs_join_by_question_id_and_preserve_response(self):
        data = load_results(DEFAULT_RUN)
        pairs = paired_questions(list(reversed(data.qa)), 'qwen')
        self.assertEqual(len(pairs), 20)
        self.assertEqual(sum(p['transition'] == 'Improved' for p in pairs), 8)
        self.assertTrue(any(p['adapted_response'].startswith(' ') for p in pairs))
        self.assertEqual(len(paired_changes([data.rows[0]])), 0)
        incomplete = paired_questions([r for r in data.qa if r['mode'] == 'baseline'], 'qwen')
        self.assertTrue(all(p['transition'] == 'Unpaired' for p in incomplete))

    def test_missing_samples_and_mixed_suites_are_reported(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [dict(r) for r in load_results(DEFAULT_RUN).rows[:2]]
            rows[1]['suite_sha256'] = 'different'
            (path / 'comparison.json').write_text(json.dumps(rows))
            data = load_results(path)
            self.assertTrue(any('suite' in issue.lower() for issue in data.issues))
            self.assertTrue(any('samples' in issue.lower() for issue in data.issues))
            self.assertEqual(paired_changes(rows), [])

    def test_dashboard_filters_and_question_inspection(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui/financial_dashboard.py')).run(timeout=20)
        self.assertFalse(app.exception)
        app.multiselect(key='models').set_value(['qwen']).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 2)
        app.selectbox(key='question_model').set_value('qwen').run()
        app.selectbox(key='transition').set_value('Improved').run()
        self.assertFalse(app.exception)
        self.assertIn('8 matching questions', ' '.join(c.value for c in app.caption))
        app.multiselect(key='models').set_value([]).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)


class CollectionTests(SavedResultsFixture):
    def test_all_tests_weight_scores_and_keep_samples_and_pairs_separate(self):
        from unittest.mock import patch

        from ui.financial_results import aggregate_results, load_collection
        original = load_results(DEFAULT_RUN)
        second = load_results(DEFAULT_RUN)
        second.rows[0]['qa_accuracy'] = 1.0
        second.rows[0]['question_count'] = 40
        with patch('ui.financial_results.load_results', side_effect=[original, second]):
            data = load_collection([Path('first'), Path('second')])
        combined = aggregate_results(data)
        qwen = next(r for r in combined if r['model'] == 'qwen' and r['mode'] == 'baseline')
        self.assertAlmostEqual(qwen['qa_accuracy'], (0.25 * 20 + 40) / 60)
        self.assertEqual(qwen['test_count'], 2)
        self.assertEqual(qwen['seconds'], original.rows[0]['seconds'] * 2)
        self.assertEqual(qwen['peak_allocated_gib'], original.rows[0]['peak_allocated_gib'])
        self.assertEqual(len(paired_changes(data.rows)), 5)  # One pair has unequal question counts.
        self.assertEqual(len(paired_questions(data.qa, 'qwen')), 40)
        self.assertEqual({p['test'] for p in paired_questions(data.qa, 'qwen')}, {'first', 'second'})

    def test_discovery_and_all_tests_ui(self):
        from unittest.mock import patch

        from streamlit.testing.v1 import AppTest

        with patch('ui.financial_results.discover_tests', return_value=[DEFAULT_RUN]):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui/financial_dashboard.py')).run(timeout=20)
            app.selectbox(key='evaluation_test').set_value('All tests').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 6)
        self.assertIn('test_count', app.dataframe[0].value.columns)

    def test_byte_weighting_and_incomplete_samples(self):
        from ui.financial_results import (
            EvaluationResults,
            aggregate_results,
            discover_tests,
        )
        row = load_results(DEFAULT_RUN).rows[0]
        rows = [{**row, 'test': name, 'document_count': 1} for name in ['a', 'b']]
        prose = [{'test': 'a', 'model': 'qwen', 'mode': 'baseline', 'bytes': 10,
                  'log_likelihood': -10 * math.log(2)},
                 {'test': 'b', 'model': 'qwen', 'mode': 'baseline', 'bytes': 30,
                  'log_likelihood': -60 * math.log(2)}]
        data = EvaluationResults(rows, [], prose, {}, [])
        self.assertAlmostEqual(aggregate_results(data)[0]['bits_per_byte'], 1.75)
        data.prose.pop()
        self.assertIsNone(aggregate_results(data)[0]['bits_per_byte'])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'nested' / 'test'
            folder.mkdir(parents=True)
            (folder / 'comparison.json').write_text('[]')
            self.assertEqual(discover_tests(Path(tmp)), [folder])

    def test_new_metrics_and_training_run_loading(self):
        from ui.financial_results import (
            infer_size_label,
            load_training_runs,
            paired_passage_deltas,
            qa_by_category,
            qa_transition_summary,
        )

        self.assertEqual(infer_size_label('small_eval'), 'small')
        self.assertEqual(infer_size_label('financial_large_v1'), 'large')
        self.assertIsNone(infer_size_label('custom'))

        qa_samples = [
            {'test': 'small', 'model': 'qwen', 'mode': 'baseline', 'id': 'q1',
             'context': 'c', 'question': 'q', 'answers': ['1'], 'response': '0', 'correct': 0, 'category': 'Revenue'},
            {'test': 'small', 'model': 'qwen', 'mode': 'adapted', 'id': 'q1',
             'context': 'c', 'question': 'q', 'answers': ['1'], 'response': '1', 'correct': 1, 'category': 'Revenue'},
            {'test': 'small', 'model': 'qwen', 'mode': 'baseline', 'id': 'q2',
             'context': 'c', 'question': 'q', 'answers': ['2'], 'response': '2', 'correct': 1, 'category': 'Cash'},
            {'test': 'small', 'model': 'qwen', 'mode': 'adapted', 'id': 'q2',
             'context': 'c', 'question': 'q', 'answers': ['2'], 'response': '2', 'correct': 1, 'category': 'Cash'},
        ]
        trans = qa_transition_summary(qa_samples)
        self.assertEqual(trans[0]['Improved'], 1)
        self.assertEqual(trans[0]['Both correct'], 1)
        self.assertEqual(trans[0]['net_flips'], 1)

        cats = {(r['category'], r['mode']): r for r in qa_by_category(qa_samples)}
        self.assertAlmostEqual(cats[('Revenue', 'adapted')]['qa_change_pp'], 100.0)
        self.assertAlmostEqual(cats[('Cash', 'adapted')]['qa_change_pp'], 0.0)

        prose = [
            {'test': 'small', 'model': 'qwen', 'mode': 'baseline', 'id': 'p1', 'bytes': 10, 'bits_per_byte': 2.5},
            {'test': 'small', 'model': 'qwen', 'mode': 'adapted', 'id': 'p1', 'bytes': 10, 'bits_per_byte': 2.0},
        ]
        deltas = paired_passage_deltas(prose)
        self.assertEqual(len(deltas), 1)
        self.assertAlmostEqual(deltas[0]['bpb_change'], -0.5)

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / 'run_1'
            run_dir.mkdir()
            (run_dir / 'metrics.json').write_text(json.dumps({
                'training': {'training_input_tokens': 1000, 'wall_seconds': 10.0, 'optimizer_steps': 5},
            }))
            (run_dir / 'token_counts.json').write_text(json.dumps({
                'training_input_tokens': 1000, 'supervised_targets': 990, 'optimizer_steps': 5,
            }))
            (run_dir / 'run_config.json').write_text(json.dumps({
                'trainable_parameters': 100, 'total_parameters': 10000,
            }))
            (run_dir / 'trainer_log.json').write_text(json.dumps([
                {'step': 1, 'loss': 3.5, 'training_input_tokens': 200},
                {'step': 5, 'loss': 2.5, 'eval_loss': 2.6, 'training_input_tokens': 1000},
            ]))
            cfg = {'tests': {'small': {'runs': [{'label': 'qwen', 'kind': 'peft', 'run_dir': str(run_dir)}]}}}
            summaries, curves = load_training_runs(cfg)
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0]['training_input_tokens'], 1000)
            self.assertAlmostEqual(summaries[0]['train_tokens_per_second'], 100.0)
            self.assertEqual(summaries[0]['trainable_parameters'], 100)
            self.assertEqual(len(curves), 2)
            # The evaluator's PEFT records expose adapter/training_config, not top-level run_dir.
            for entry in [
                {'label': 'qwen', 'adapter': str(run_dir / 'adapter'), 'training_config': {'run_dir': str(run_dir)}},
                {'label': 'qwen', 'adapter': str(run_dir / 'adapter')},
            ]:
                summaries, curves = load_training_runs({'tests': {'small': {'runs': [entry]}}})
                self.assertEqual(len(summaries), 1)
                self.assertEqual(summaries[0]['training_input_tokens'], 1000)
                self.assertEqual(len(curves), 2)

    def test_dashboard_renders_new_charts_with_synthetic_results(self):
        from unittest.mock import patch

        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for size, acc_base, acc_ad, bpb_base, bpb_ad in [
                ('small', 0.2, 0.5, 2.5, 2.1),
                ('large', 0.3, 0.7, 2.4, 1.9),
            ]:
                test_dir = root / size
                run_dir = root / f'train_{size}'
                run_dir.mkdir(parents=True)
                (run_dir / 'metrics.json').write_text(json.dumps({'training': {'training_input_tokens': 500, 'wall_seconds': 5.0}}))
                (run_dir / 'token_counts.json').write_text(json.dumps({'training_input_tokens': 500, 'supervised_targets': 495, 'optimizer_steps': 5}))
                (run_dir / 'run_config.json').write_text(json.dumps({'trainable_parameters': 50, 'total_parameters': 5000}))
                (run_dir / 'trainer_log.json').write_text(json.dumps([{'step': 1, 'loss': 3.0, 'eval_loss': 3.1, 'training_input_tokens': 500}]))
                test_dir.mkdir(parents=True)
                rows = [
                    {'model': 'qwen', 'model_id': 'Qwen/Qwen2.5-0.5B', 'mode': 'baseline', 'suite_sha256': f'sha_{size}',
                     'qa_accuracy': acc_base, 'bits_per_byte': bpb_base, 'seconds': 1.0, 'peak_allocated_gib': 1.2,
                     'model_parameters': 5000, 'question_count': 1, 'document_count': 1, 'dtype': 'torch.float32'},
                    {'model': 'qwen', 'model_id': 'Qwen/Qwen2.5-0.5B', 'mode': 'adapted', 'suite_sha256': f'sha_{size}',
                     'qa_accuracy': acc_ad, 'bits_per_byte': bpb_ad, 'seconds': 1.1, 'peak_allocated_gib': 1.3,
                     'model_parameters': 5000, 'question_count': 1, 'document_count': 1, 'dtype': 'torch.float32'},
                ]
                (test_dir / 'comparison.json').write_text(json.dumps(rows))
                (test_dir / 'evaluation_config.json').write_text(json.dumps({
                    'suite_sha256': f'sha_{size}',
                    'runs': [{'label': 'qwen', 'kind': 'peft', 'run_dir': str(run_dir)}],
                }))
                for mode, acc, bpb in [('baseline', acc_base, bpb_base), ('adapted', acc_ad, bpb_ad)]:
                    mdir = test_dir / f'qwen_{mode}'
                    mdir.mkdir()
                    samples = [
                        {'task': 'financial_qa', 'doc': {'id': 'q1', 'context': 'c', 'question': 'q', 'answers': ['1'], 'category': 'Revenue'},
                         'filtered_resps': ['1' if acc >= 0.5 else '0'], 'acc': 1.0 if acc >= 0.5 else 0.0},
                        {'task': 'financial_prose', 'doc': {'id': 'p1', 'text': 'hello'},
                         'bits_per_byte': [-bpb * 5 * math.log(2), 5]},
                    ]
                    (mdir / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
            with patch('ui.financial_results.RESULTS_ROOT', root), \
                 patch('ui.financial_results.DEFAULT_RUN', root / 'small'), \
                 patch('ui.financial_results.discover_tests', return_value=[root / 'small', root / 'large']):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'ui/financial_dashboard.py')).run(timeout=20)
                self.assertFalse(app.exception)
                app.selectbox(key='evaluation_test').set_value('All tests').run()
                self.assertFalse(app.exception)
                self.assertTrue(any('Incompatible evaluations' in warning.value for warning in app.warning))
                compatible = next(box for box in app.selectbox if box.label == 'Compatible comparison group')
                compatible.set_value(compatible.options[1]).run()
                self.assertFalse(app.exception)

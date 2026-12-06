import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.financial_eval import qa_results
from src.qa_protocol import answer_metrics, paired_summary, qa_summary


class QAProtocolTests(unittest.TestCase):
    def test_strict_preserved_and_numerical_policy(self):
        doc = {'answers': ['$10 million']}
        for response in ('$10 million.', '10000000', 'USD 10 million'):
            with self.subTest(response=response):
                result = qa_results(doc, [response])
                self.assertEqual(result['acc'], 0)
                self.assertEqual(result['normalized_amount_accuracy'], 1)
                self.assertEqual(result['format_compliance'], 0)
        for response in ('€10 million', '$10 million or $20 million', 'It is $10 million', '$10,00', '$10 million%'):
            self.assertEqual(qa_results(doc, [response])['normalized_amount_accuracy'], 0, response)
        self.assertEqual(qa_results(doc, ['$20 million'])['format_compliance'], 1)
        self.assertEqual(answer_metrics('', doc['answers'], 0)['error_category'], 'empty_answer')
        self.assertEqual(answer_metrics('$10 million or $20 million', doc['answers'], 0)['error_category'], 'ambiguous_response')

    def test_intervals_and_paired_identity(self):
        def sample(index, correct):
            return {'doc': {'id': str(index), 'answers': ['$10']}, 'acc': correct,
                    'normalized_amount_accuracy': correct, 'format_compliance': correct,
                    'error_category': 'correct' if correct else 'wrong_amount'}
        base = [sample(i, c) for i, c in enumerate([0, 1, 0, 1])]
        after = [sample(i, c) for i, c in enumerate([1, 0, 0, 1])]
        stats = paired_summary(base, list(reversed(after)))['acc']
        self.assertEqual([stats[k] for k in ('improved', 'regressed', 'unchanged_correct', 'unchanged_wrong')], [1, 1, 1, 1])
        self.assertEqual(stats['change'], 0)
        self.assertLess(stats['ci95'][0], 0)
        self.assertGreater(stats['ci95'][1], 0)
        self.assertEqual(stats, paired_summary(base, after)['acc'])
        self.assertGreater(qa_summary([sample(0, 0)])['acc']['ci95'][1], 0)
        with self.assertRaises(ValueError):
            paired_summary(base, after[:-1])
        with self.assertRaises(ValueError):
            paired_summary(base, after + [after[0]])
        after[0]['doc']['answers'] = ['$20']
        with self.assertRaises(ValueError):
            paired_summary(base, after)

    def test_hf_generation_overrides_inherited_2048_and_is_greedy(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        from src.financial_harness import FinancialHFLM

        model = GPT2LMHeadModel(GPT2Config(vocab_size=8, n_positions=64, n_embd=8,
                                         n_layer=1, n_head=1, eos_token_id=None, pad_token_id=0))
        model.eval()
        model.generation_config.max_new_tokens = 2048
        model.generation_config.do_sample = True
        wrapper = SimpleNamespace(model=model, tokenizer=SimpleNamespace(pad_token_id=0),
                                  device=torch.device('cpu'), mixed_precision_dtype=None)
        with patch('src.financial_harness.stop_sequences_criteria', return_value=[]), \
                patch.object(model, 'generate', wraps=model.generate) as generate:
            output = FinancialHFLM._model_generate(wrapper, torch.tensor([[1, 2]]), 50, ['\n'])
        self.assertEqual(output.shape[1], 50)
        self.assertEqual(generate.call_args.kwargs['generation_config'].max_new_tokens, 48)
        self.assertFalse(generate.call_args.kwargs['generation_config'].do_sample)
        self.assertNotIn('max_length', generate.call_args.kwargs)
        self.assertEqual(model.generation_config.max_new_tokens, 2048)
        with self.assertRaises(ValueError):
            FinancialHFLM._model_generate(wrapper, torch.tensor([[1, 2]]), 40, ['\n'])

    def test_scratch_budget_eos_and_newline(self):
        import torch

        from src.scratch_harness import ScratchHarness

        class Model:
            def __init__(self, token):
                self.token = token
                self.calls = 0

            def __call__(self, inputs):
                self.calls += 1
                logits = torch.zeros(1, inputs.shape[1], 8)
                logits[:, :, self.token] = 1
                return logits, None

        model = Model(2)
        wrapper = SimpleNamespace(tok_encode=lambda text: [1], max_length=64,
                                  device='cpu', model=model, tokenizer=SimpleNamespace(eot_token=7))
        request = SimpleNamespace(args=('prompt', {'max_gen_toks': 48}))
        with patch('src.scratch_harness.safe_decode', side_effect=lambda tokenizer, ids: 'x' * len(ids)):
            self.assertEqual(len(ScratchHarness.generate_until(wrapper, [request])[0]), 48)
        self.assertEqual(model.calls, 48)
        wrapper.model = Model(7)
        self.assertEqual(ScratchHarness.generate_until(wrapper, [request]), [''])
        wrapper.model = Model(2)
        with patch('src.scratch_harness.safe_decode', return_value='answer\nignored'):
            self.assertEqual(ScratchHarness.generate_until(wrapper, [request]), ['answer'])
        self.assertEqual(wrapper.model.calls, 1)
        request.args = ('prompt', {'max_gen_toks': 2048})
        with self.assertRaises(ValueError):
            ScratchHarness.generate_until(wrapper, [request])

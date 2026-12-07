import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.checkpoint import atomic_save
from src.inference.generate import Generator, main, resolve_source, run_workers
from src.models.factory import build_model
from src.tokenizer import BPETokenizer


class GenerationTests(unittest.TestCase):
    def scratch(self, root, arch='modern'):
        tokenizer = BPETokenizer.train('Revenue increased by $10 million.', 257)
        config = {'arch': arch, 'vocab_size': tokenizer.n_vocab, 'context_length': 16,
                  'n_embed': 16, 'n_head': 2, 'n_blocks': 1, 'tokenizer': tokenizer.to_dict()}
        model = build_model(config)
        path = root / f'{arch}.pt'
        atomic_save({'model_state_dict': model.state_dict(), 'config': config}, path)
        return path

    def test_real_scratch_classic_modern_and_rolling_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arch in ('classic', 'modern'):
                path = self.scratch(root, arch)
                output = root / f'{arch}.jsonl'
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = main(['--model', str(path), '--device', 'cpu', '--prompt', 'Revenue',
                                 '--max-new-tokens', '20', '--output', str(output)])
                self.assertEqual(rows[0]['device'], 'cpu')
                self.assertLessEqual(rows[0]['generated_tokens'], 20)
                self.assertEqual(json.loads(output.read_text())['prompt'], 'Revenue')
                self.assertTrue(rows[0]['text'].startswith('Revenue'))
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(['--model', str(path), '--prompt', 'Revenue', '--output', str(output)])

    def test_real_hf_and_peft_loading(self):
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, adapter = root / 'base', root / 'adapter'
            tokenizer = Tokenizer(WordLevel({'<eos>': 0, '<unk>': 1, 'Revenue': 2, 'increased': 3}, unk_token='<unk>'))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='<eos>', unk_token='<unk>', pad_token='<eos>')
            tokenizer.save_pretrained(base)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=4, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                max_position_embeddings=32, eos_token_id=0, pad_token_id=0))
            model.generation_config.max_new_tokens = 2048
            model.save_pretrained(base)
            model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=2, lora_alpha=4,
                                                   target_modules=['q_proj', 'v_proj']))
            model.save_pretrained(adapter)
            # Generic adapters are supported without a project run_config.json.
            config = json.loads((adapter / 'adapter_config.json').read_text())
            config['base_model_name_or_path'] = str(base)
            (adapter / 'adapter_config.json').write_text(json.dumps(config))
            tokenizer.save_pretrained(adapter)
            for source in (base, adapter):
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = main(['--model', str(source), '--device', 'cpu', '--prompt', 'Revenue', '--max-new-tokens', '3'])
                self.assertLessEqual(rows[0]['generated_tokens'], 3)
                self.assertIn(rows[0]['source']['backend'], ['hf', 'peft'])
            # Verify actual device-map arguments without requiring NVIDIA hardware.
            args = SimpleNamespace(device='cuda', dtype='float32', parallel='model', gpus=2)
            with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.set_device'), \
                 patch('torch.cuda.mem_get_info', return_value=(10**9, 10**9)), \
                 patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model) as load:
                Generator(resolve_source(str(base)), args)
            self.assertEqual(load.call_args.kwargs['device_map'], 'balanced')
            self.assertEqual(set(load.call_args.kwargs['max_memory']), {0, 1})

    def test_context_and_eos_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.scratch(Path(directory))
            args = SimpleNamespace(device='cpu', dtype='auto', parallel='replicas', chat=False,
                                   seed=42, truncate_prompt=False, max_new_tokens=5, temperature=0,
                                   top_k=0, top_p=1, stop=[])
            generator = Generator(resolve_source(str(path)), args)
            with self.assertRaisesRegex(ValueError, 'exceeds scratch context'):
                generator.generate('x' * 40, 0)
            args.truncate_prompt = True
            with patch('src.inference.generate.sample_next_token', return_value=torch.tensor([[generator.tokenizer.eot_token]])):
                row = generator.generate('x' * 40, 0)
            self.assertEqual(row['completion'], '')
            self.assertEqual(row['generated_tokens'], 1)
            self.assertTrue(row['prompt_truncated'])
            with patch('src.inference.generate.sample_next_token', return_value=torch.tensor([[ord('!')]])):
                args.stop = ['!']
                row = generator.generate('x', 0)
            self.assertEqual(row['completion'], '')
            self.assertEqual(row['generated_tokens'], 1)

    def test_replica_workers_disjoint_prompts_and_stable_order(self):
        commands = []
        def launch(command, **kwargs):
            commands.append(command)
            path = Path(command[command.index('--_payload') + 1])
            payload = json.loads(path.read_text())
            rank = int(command[command.index('--_rank') + 1])
            path.with_name(f'rank_{rank}.json').write_text(json.dumps([
                {'id': i, 'prompt': prompt} for i, prompt in enumerate(payload['prompts']) if i % 2 == rank]))
            return SimpleNamespace(wait=lambda **kwargs: 0, poll=lambda: 0)
        args = SimpleNamespace(gpus=2, _argv=['--model', 'example/base', '--gpus', '2'])
        with patch('src.inference.generate.subprocess.Popen', side_effect=launch):
            rows = run_workers(args, {'backend': 'hf', 'base': 'example/base'}, ['a', 'b', 'c', 'd'])
        self.assertEqual([row['prompt'] for row in rows], ['a', 'b', 'c', 'd'])
        self.assertEqual(len(commands), 2)
        self.assertNotIn('torchrun', str(commands))
        with patch('src.inference.generate.subprocess.Popen', return_value=SimpleNamespace(wait=lambda **kwargs: 1, poll=lambda: 1)), \
             self.assertRaisesRegex(RuntimeError, 'worker failed'):
            run_workers(args, {}, ['a', 'b'])

    def test_run_and_experiment_selection_and_invalid_gpu_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = self.scratch(root)
            run = root / 'run'
            (run / 'model').mkdir(parents=True)
            (run / 'model/model.pt').write_bytes(checkpoint.read_bytes())
            (run / 'run_config.json').write_text(json.dumps({'kind': 'scratch'}))
            (run / 'run_status.json').write_text(json.dumps({'status': 'complete'}))
            self.assertEqual(resolve_source(str(run))['backend'], 'scratch')
            with self.assertRaisesRegex(ValueError, 'no recorded'):
                resolve_source(str(run), 'best')
            from src.validation_checkpoints import ValidationTracker
            tracker = ValidationTracker(run, {'method': 'test_fixed_validation'})
            def save_best(folder):
                destination = folder / 'model.pt'
                destination.write_bytes(checkpoint.read_bytes())
                return destination
            tracker.consider(2.0, 1, save_best, {'training_input_tokens': 16})
            self.assertIn('/best/', resolve_source(str(run), 'best')['path'])
            registry = {'selected_runs': {'scratch': 'attempt_002'},
                        'runs': {'scratch': {'attempt_002': {'status': 'complete', 'path': str(run)}}}}
            with patch('src.experiments.Experiment') as experiment, contextlib.redirect_stdout(io.StringIO()):
                experiment.return_value.registry.return_value = registry
                rows = main(['--experiment', 'example', '--family', 'scratch', '--prompt', 'Hi',
                             '--device', 'cpu', '--max-new-tokens', '1'])
            self.assertEqual(len(rows), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(len(main(['--model', str(run), '--checkpoint', 'best', '--device', 'cpu',
                                           '--prompt', 'Hi', '--max-new-tokens', '1'])), 1)
            with patch('torch.cuda.is_available', return_value=False), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['--model', str(checkpoint), '--prompt', 'Hi', '--gpus', '2'])

"""Text continuation from project checkpoints, PEFT adapters, and HF causal LMs."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import torch

from src.checkpoint import (
    load_checkpoint,
    load_model_weights,
    model_config_from_checkpoint,
    model_state_from_checkpoint,
)
from src.inference.sampling import sample_next_token
from src.models.factory import build_model
from src.tokenizer import safe_decode, tokenizer_from_spec

ROOT = Path(__file__).resolve().parents[2]


def resolve_source(value, checkpoint='final'):
    path = Path(value).expanduser()
    if path.is_file():
        if path.suffix not in {'.pt', '.pth'}:
            raise ValueError('Pass a scratch .pt/.pth checkpoint or a model/adapter directory.')
        if checkpoint != 'final':
            raise ValueError('--checkpoint best requires a run directory.')
        return {'backend': 'scratch', 'path': str(path.resolve())}
    if not path.exists():
        if path.is_absolute() or str(value).startswith(('.', '~')):
            raise ValueError(f'Model path does not exist: {path}')
        if checkpoint != 'final':
            raise ValueError('--checkpoint best requires a run directory.')
        return {'backend': 'hf', 'base': str(value), 'revision': 'main'}
    path = path.resolve()
    config_path = path / 'run_config.json'
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    is_run = (path / 'model/model.pt').is_file() or (path / 'adapter/adapter_config.json').is_file()
    if is_run:
        from src.validation_checkpoints import select_checkpoint
        status_path = path / 'run_status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('status') != 'complete':
            raise ValueError('Run is not complete. Pass an explicit saved checkpoint to inspect intermediate weights.')
        scratch = (path / 'model/model.pt').is_file()
        selected = select_checkpoint({'label': path.name, 'kind': 'scratch' if scratch else 'peft',
                                      'training_config': {**config, 'run_dir': str(path)}}, checkpoint)
        if scratch:
            return {'backend': 'scratch', 'path': selected['checkpoint_file'],
                    'selected_checkpoint': selected['selected_checkpoint']}
        source = resolve_source(selected['adapter'])
        source['selected_checkpoint'] = selected['selected_checkpoint']
        return source
    if checkpoint != 'final':
        raise ValueError('--checkpoint best requires a run directory.')
    if (path / 'adapter_config.json').is_file():
        adapter = json.loads((path / 'adapter_config.json').read_text())
        base = config.get('MODEL_ID') or adapter['base_model_name_or_path']
        revision = config.get('model_sha') or adapter.get('revision') or 'main'
        return {'backend': 'peft', 'path': str(path), 'base': base,
                'revision': None if revision.startswith('local:') else revision}
    if (path / 'model.pt').is_file():
        return {'backend': 'scratch', 'path': str(path / 'model.pt')}
    if (path / 'config.json').is_file():
        return {'backend': 'hf', 'base': str(path), 'revision': None}
    raise ValueError(f'Unrecognized model directory: {path}')


def read_prompts(args):
    prompts = list(args.prompt or [])
    if args.prompts_file:
        with Path(args.prompts_file).open() as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get('prompt'), str):
                        raise ValueError('Each JSONL row must contain a string prompt.')
                    prompts.append(row['prompt'])
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError('Supply at least one nonempty --prompt or --prompts-file JSONL record.')
    return prompts


class Generator:
    def __init__(self, source, args, rank=0):
        self.source, self.args = source, args
        device = args.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        if device == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA unavailable; use --device mps on Apple Silicon or --device cpu.')
            torch.cuda.set_device(rank)
            device = f'cuda:{rank}'
        if device == 'mps' and not torch.backends.mps.is_available():
            raise ValueError('Apple MPS is unavailable.')
        self.device = torch.device(device)
        if args.dtype == 'auto':
            dtype = torch.bfloat16 if self.device.type == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
        else:
            dtype = getattr(torch, args.dtype)
        if source['backend'] == 'scratch':
            if args.parallel == 'model':
                raise ValueError('Scratch model sharding is unsupported. Use replicas for multiple prompts.')
            saved = load_checkpoint(source['path'], 'cpu')
            config = model_config_from_checkpoint(saved)
            if not config or not config.get('tokenizer'):
                raise ValueError('Scratch checkpoint needs model config and tokenizer metadata.')
            self.model = build_model(config)
            load_model_weights(self.model, model_state_from_checkpoint(saved, extra_prefixes=('transformer.',)), source=source['path'])
            self.model.to(device=self.device, dtype=dtype).eval()
            self.tokenizer = tokenizer_from_spec(config['tokenizer'])
            self.context = min(config['context_length'], config.get('t_context_length', config['context_length']))
            if args.chat:
                raise ValueError('--chat requires a Hugging Face tokenizer with a chat template.')
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            kwargs = {'dtype': dtype, 'trust_remote_code': False}
            if source.get('revision'):
                kwargs['revision'] = source['revision']
            if args.parallel == 'model':
                if self.device.type != 'cuda':
                    raise ValueError('Model sharding requires CUDA.')
                kwargs.update(device_map='balanced', max_memory={i: int(torch.cuda.mem_get_info(i)[0] * .85) for i in range(args.gpus)})
            self.model = AutoModelForCausalLM.from_pretrained(source['base'], **kwargs)
            tokenizer_kwargs = {'revision': source['revision']} if source['backend'] == 'hf' and source.get('revision') else {}
            self.tokenizer = AutoTokenizer.from_pretrained(source.get('path', source['base']), **tokenizer_kwargs)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if source['backend'] == 'peft':
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, source['path'], is_trainable=False)
            if args.parallel != 'model':
                self.model.to(self.device)
            self.model.eval()
            limits = [getattr(self.model.config, key, None) for key in ('max_position_embeddings', 'n_positions')]
            limits.append(self.tokenizer.model_max_length)
            self.context = min(v for v in limits if isinstance(v, int) and 1 < v < 10**8)
            if args.parallel == 'model':
                print('[load] device map:', getattr(self.model, 'hf_device_map', {}), file=sys.stderr)
        print(f'[load] {source["backend"]} | device={self.device} | dtype={dtype} | context={self.context}', file=sys.stderr)

    def synchronize(self):
        if self.device.type == 'cuda':
            for i in (range(self.args.gpus) if self.args.parallel == 'model' else [self.device.index]):
                torch.cuda.synchronize(i)
        elif self.device.type == 'mps':
            torch.mps.synchronize()

    @torch.inference_mode()
    def generate(self, prompt, index):
        args = self.args
        torch.manual_seed(args.seed + index)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed + index)
        self.synchronize()
        start = time.perf_counter()
        if self.source['backend'] == 'scratch':
            ids = self.tokenizer.encode_ordinary(prompt)
            if len(ids) > self.context and not args.truncate_prompt:
                raise ValueError('Prompt exceeds scratch context; shorten it or pass --truncate-prompt.')
            truncated = len(ids) > self.context
            ids = ids[-self.context:]
            emitted, sampled = [], 0
            cache = self.model.new_cache(1) if hasattr(self.model, 'new_cache') else None
            hidden = self.model.forward_hidden(torch.tensor([ids], device=self.device), cache) if cache is not None else None
            for sampled in range(1, args.max_new_tokens + 1):
                logits = self.model.lm_head(hidden[:, -1, :]) if cache is not None else self.model(torch.tensor([(ids + emitted)[-self.context:]], device=self.device))[0][:, -1, :]
                logits[:, self.tokenizer.n_vocab:] = -float('inf')
                token = int(sample_next_token(logits, temperature=args.temperature or 1,
                                             top_k=args.top_k, top_p=args.top_p, greedy=args.temperature == 0).item())
                if token == self.tokenizer.eot_token:
                    break
                emitted.append(token)
                if any(marker in safe_decode(self.tokenizer, emitted) for marker in args.stop):
                    break
                if cache is not None:
                    if cache.length >= self.context:
                        cache.reset()
                        hidden = self.model.forward_hidden(torch.tensor([(ids + emitted)[-max(1, self.context // 2):]], device=self.device), cache)
                    else:
                        hidden = self.model.forward_hidden(torch.tensor([[token]], device=self.device), cache)
            completion = safe_decode(self.tokenizer, emitted)
            input_tokens = len(ids)
        else:
            from transformers import StoppingCriteria, StoppingCriteriaList
            text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True) if args.chat else prompt
            inputs = self.tokenizer(text, return_tensors='pt', add_special_tokens=not args.chat)
            limit = self.context - args.max_new_tokens
            if limit < 1:
                raise ValueError('Answer budget exceeds the model context.')
            input_tokens = inputs['input_ids'].shape[1]
            truncated = input_tokens > limit
            if truncated and not args.truncate_prompt:
                raise ValueError('Prompt plus answer exceeds model context; shorten it or pass --truncate-prompt.')
            inputs = {key: value[:, -limit:].to(self.model.get_input_embeddings().weight.device) for key, value in inputs.items()}
            input_tokens = inputs['input_ids'].shape[1]
            config = deepcopy(self.model.generation_config)
            config.max_new_tokens, config.do_sample = args.max_new_tokens, args.temperature > 0
            config.temperature = args.temperature or 1
            config.top_p = args.top_p if config.do_sample else 1
            config.top_k = args.top_k if config.do_sample else 50
            config.num_beams, config.num_return_sequences = 1, 1
            config.min_length, config.min_new_tokens = 0, None
            config.pad_token_id, config.use_cache = self.tokenizer.pad_token_id, True
            tokenizer, markers = self.tokenizer, args.stop
            class StopMarkers(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return any(marker in tokenizer.decode(input_ids[0, input_tokens:], skip_special_tokens=True) for marker in markers)
            output = self.model.generate(**inputs, generation_config=config,
                                         stopping_criteria=StoppingCriteriaList([StopMarkers()]) if markers else None)
            sampled = output.shape[1] - input_tokens
            completion = self.tokenizer.decode(output[0, input_tokens:], skip_special_tokens=True)
        for marker in args.stop:
            completion = completion.split(marker)[0]
        self.synchronize()
        seconds = time.perf_counter() - start
        return {'id': index, 'prompt': prompt, 'completion': completion, 'text': prompt + completion,
                'source': self.source, 'device': str(self.device), 'parallel': args.parallel,
                'dtype': str(next(self.model.parameters()).dtype),
                'device_map': {str(k): str(v) for k, v in getattr(self.model, 'hf_device_map', {}).items()},
                'seed': args.seed + index,
                'generation': {'max_new_tokens': args.max_new_tokens, 'temperature': args.temperature,
                               'top_p': args.top_p, 'top_k': args.top_k, 'stop': args.stop},
                'input_tokens': input_tokens, 'generated_tokens': sampled,
                'prompt_truncated': truncated, 'seconds': seconds,
                'tokens_per_second': sampled / seconds if seconds else None}


def run_workers(args, source, prompts):
    """Independent processes; no DDP/NCCL collectives or shared output writes."""
    with tempfile.TemporaryDirectory(prefix='llm-flow-generate-') as directory:
        payload = Path(directory) / 'payload.json'
        payload.write_text(json.dumps({'source': source, 'prompts': prompts}))
        workers = []
        try:
            for rank in range(args.gpus):
                command = [sys.executable, '-u', str(ROOT / 'scripts/generate_text.py'), *args._argv,
                           '--_payload', str(payload), '--_rank', str(rank)]
                workers.append(subprocess.Popen(command, cwd=ROOT))
            while True:
                codes = [worker.poll() for worker in workers]
                if any(code is not None and code != 0 for code in codes):
                    raise RuntimeError('A generation worker failed; no combined output was published.')
                if all(code is not None for code in codes):
                    break
                time.sleep(.05)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        rows = [row for rank in range(args.gpus)
                for row in json.loads((Path(directory) / f'rank_{rank}.json').read_text())]
        if sorted(row['id'] for row in rows) != list(range(len(prompts))):
            raise ValueError('Generation workers returned missing or duplicate prompt IDs.')
        return sorted(rows, key=lambda row: row['id'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', help='Scratch run/checkpoint, PEFT run/adapter, HF directory or Hub model ID.')
    source.add_argument('--experiment', help='Named experiment; requires --family.')
    parser.add_argument('--family', choices=['scratch', 'qwen05b', 'qwen', 'pythia', 'smollm2'])
    parser.add_argument('--attempt', default='selected', help='Explicit attempt ID or selected (default).')
    parser.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    parser.add_argument('--prompt', action='append')
    parser.add_argument('--prompts-file', help='JSONL records with a prompt field.')
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--parallel', choices=['replicas', 'model'], default='replicas')
    parser.add_argument('--dtype', choices=['auto', 'float32', 'float16', 'bfloat16'], default='auto')
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0, help='0 = greedy; positive values enable sampling.')
    parser.add_argument('--top-p', type=float, default=1)
    parser.add_argument('--top-k', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stop', action='append', default=[])
    parser.add_argument('--truncate-prompt', action='store_true')
    parser.add_argument('--chat', action='store_true', help='Use the HF tokenizer chat template instead of raw continuation.')
    parser.add_argument('--output', help='New JSONL output file; existing files are never overwritten.')
    parser.add_argument('--_payload', help=argparse.SUPPRESS)
    parser.add_argument('--_rank', type=int, default=0, help=argparse.SUPPRESS)
    original_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(original_argv)
    args._argv = original_argv
    try:
        if args.gpus < 1 or args.max_new_tokens < 1 or not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1 or args.top_k < 0 or any(not marker for marker in args.stop):
            raise ValueError('Invalid GPU count, generation budget, sampling settings, or empty stop marker.')
        if args._payload:
            payload = json.loads(Path(args._payload).read_text())
            args.device = 'cuda'
            generator = Generator(payload['source'], args, args._rank)
            rows = [generator.generate(prompt, i) for i, prompt in enumerate(payload['prompts']) if i % args.gpus == args._rank]
            Path(args._payload).with_name(f'rank_{args._rank}.json').write_text(json.dumps(rows))
            return rows
        if int(os.environ.get('WORLD_SIZE', '1')) > 1:
            raise ValueError('Launch this script directly with --gpus N; do not wrap it in torchrun.')
        if args.output and Path(args.output).exists():
            raise ValueError('Output already exists; choose a new JSONL filename.')
        if args.experiment:
            from src.experiments import Experiment
            if not args.family:
                raise ValueError('--experiment requires --family.')
            experiment = Experiment(args.experiment)
            registry = experiment.registry()
            attempt = registry['selected_runs'].get(args.family) if args.attempt == 'selected' else args.attempt
            if attempt not in registry['runs'].get(args.family, {}) or registry['runs'][args.family][attempt]['status'] != 'complete':
                raise ValueError('Choose a completed registered attempt for this model family.')
            value = registry['runs'][args.family][attempt]['path']
        else:
            value = args.model
        resolved = resolve_source(value, args.checkpoint)
        if resolved['backend'] == 'scratch' and args.parallel == 'model':
            raise ValueError('Scratch model sharding is unsupported; use --parallel replicas with multiple prompts.')
        prompts = read_prompts(args)
        if args.gpus > 1 or args.parallel == 'model':
            if args.device not in {'auto', 'cuda'} or not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
                raise ValueError(f'Requested {args.gpus} CUDA GPUs; check device choice and CUDA_VISIBLE_DEVICES.')
            args.device = 'cuda'
        if args.gpus > 1 and args.parallel == 'replicas':
            if len(prompts) < args.gpus:
                raise ValueError('Replica mode needs at least one prompt per GPU. Use fewer GPUs or HF --parallel model for weight sharding.')
            rows = run_workers(args, resolved, prompts)
        else:
            generator = Generator(resolved, args)
            rows = [generator.generate(prompt, i) for i, prompt in enumerate(prompts)]
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            print('Saved generations:', path, file=sys.stderr)
        for row in rows:
            print(f'--- Prompt {row["id"] + 1} ---\n{row["text"]}\n')
        return rows
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')

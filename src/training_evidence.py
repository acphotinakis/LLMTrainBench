"""Portable measured training evidence; never reconstruct counts from budgets."""
import json
from pathlib import Path

from src.validation_checkpoints import digest_file


def read_optional(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def training_summary(runs):
    summaries, warnings = [], []
    for run in runs:
        config = run['training_config']
        root = Path(config['run_dir'])
        metrics = read_optional(root / 'metrics.json', {})
        stats = read_optional(root / 'data_stats.json', {})
        training = metrics.get('training', {})
        counts = read_optional(root / 'token_counts.json', training)
        args = config.get('args', config.get('config', {}))
        scratch = run.get('kind') == 'scratch'
        batch = args.get('t_batch_size') if scratch else config.get('MICRO_BATCH')
        accum = args.get('grad_accum_steps', 1) if scratch else config.get('GRAD_ACCUM')
        world = args.get('world_size') if scratch else config.get('world_size')
        tokens = counts.get('training_input_tokens')
        corpus = stats.get('train', {}).get('packed_tokens', stats.get('train', {}).get('tokens'))
        runtime = next((training.get(k) for k in ('train_runtime', 'training_seconds', 'wall_seconds')
                        if isinstance(training.get(k), (int, float)) and training[k] > 0), None)
        if not scratch and (config.get('resume_history') or training.get('resume_finalization_only')):
            # Trainer runtime describes the latest invocation, not cumulative
            # exposure. Dividing all-resume tokens by it would inflate throughput.
            runtime = None
        curves = [{k: row.get(k) for k in ('step', 'loss', 'eval_loss', 'training_input_tokens')}
                  for row in read_optional(root / 'trainer_log.json', [])
                  if isinstance(row, dict) and ('loss' in row or 'eval_loss' in row)]
        summary = {'model': run['label'], 'kind': 'scratch' if scratch else 'peft',
                   'training_input_tokens': tokens, 'supervised_targets': counts.get('supervised_targets'),
                   'optimizer_steps': counts.get('optimizer_steps'),
                   'effective_batch': batch * accum * world if all(isinstance(v, int) for v in (batch, accum, world)) else None,
                   'learning_rate': args.get('t_lr' if scratch else 'learning_rate'),
                   'lora_rank': None if scratch else args.get('lora_r'),
                   'sample_sha256': config.get('shared_sample_sha256'),
                   'corpus_tokens': corpus,
                   'token_equivalent_epochs': tokens / corpus if tokens is not None and corpus else None,
                   'corpus_denominator_kind': ('packed_tokens' if 'packed_tokens' in stats.get('train', {}) else 'raw_hdf5_tokens') if corpus else None,
                   'validation_metrics': metrics.get('adapted'),
                   'baseline_metrics': metrics.get('baseline'),
                   'selected_checkpoint': run.get('selected_checkpoint'),
                   'selected_training_input_tokens': run.get('selected_checkpoint', {}).get('token_counts', {}).get('training_input_tokens'),
                   'selected_optimizer_steps': run.get('selected_checkpoint', {}).get('step'),
                   'train_runtime_seconds': runtime,
                   'train_tokens_per_second': tokens / runtime if tokens is not None and runtime else None,
                   'trainable_parameters': config.get('trainable_parameters'),
                   'total_parameters': config.get('total_parameters'), 'curves': curves}
        summary['source_sha256'] = {name: digest_file(root / name) for name in
                                    ('run_config.json', 'token_counts.json', 'data_stats.json', 'metrics.json',
                                     'trainer_log.json', 'checkpoint_selection.json') if (root / name).is_file()}
        required = ['training_input_tokens', 'optimizer_steps', 'effective_batch', 'learning_rate',
                    'sample_sha256', 'corpus_tokens', 'validation_metrics', 'selected_checkpoint',
                    'train_runtime_seconds']
        if not scratch:
            required.append('lora_rank')
        summary['missing_fields'] = [key for key in required if summary[key] is None]
        if summary['selected_optimizer_steps'] is None:
            summary['missing_fields'].append('selected_optimizer_steps')
        if summary['selected_training_input_tokens'] is None:
            summary['missing_fields'].append('selected_training_input_tokens')
        if not curves:
            summary['missing_fields'].append('curves')
        warnings.extend(f'{run["label"]}: missing {key}' for key in summary['missing_fields'])
        summaries.append(summary)
    return {'schema_version': 1, 'runs': summaries, 'warnings': warnings}

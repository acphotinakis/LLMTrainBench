"""Run size-specific named experiments, freezing all holdouts before sampling."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import MODELS, ROOT, Experiment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-prefix', default='financial', help='Names are PREFIX_small_v1, PREFIX_medium_v1, PREFIX_large_v1.')
    parser.add_argument('--sizes', nargs='+', choices=['small', 'medium', 'large'], default=['small', 'medium', 'large'])
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=['qwen05b', 'qwen', 'pythia', 'smollm2', 'scratch'])
    parser.add_argument('--device', choices=['auto', 'mps', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--smoke', action='store_true', help='20 sampled documents, two test questions, tiny scratch dimensions, two updates.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--parquet-dir', help='Optional existing raw corpus directory.')
    parser.add_argument('--resume', action='store_true', help='Skip validated completed models and resume incomplete attempts in these experiments.')
    parser.add_argument('--evaluate', action='store_true', help='Score the selected models after training, under each experiment.')
    for flag in ['steps', 'batch-size', 'grad-accum', 'eval-every', 'checkpoint-every', 'final-eval-iters', 'eval-iters']:
        parser.add_argument(f'--scratch-{flag}', type=int)
    args = parser.parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, int) and not isinstance(value, bool) and value < 1:
            parser.error(f'{key} must be positive')
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.models)) != len(args.models):
        parser.error('Sizes and models must be unique.')
    if args.gpus > 1:
        if args.device not in {'auto', 'cuda'}:
            parser.error('--gpus > 1 requires CUDA.')
        args.device = 'cuda'
    Experiment(args.experiment_prefix)  # Reject path traversal before creating anything.
    return args


def run_batch(args):
    def execute(command):
        argv = [sys.executable, '-u', *command]
        print('+', shlex.join(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=ROOT, check=True)

    experiments = [(size, f'{args.experiment_prefix}_{size}_v1') for size in args.sizes]
    if not args.dry_run and args.device == 'cuda':
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
            raise ValueError(f'Requested {args.gpus} CUDA GPUs, but only {torch.cuda.device_count()} are visible.')
    if args.download:
        if args.parquet_dir:
            raise ValueError('--download uses the default raw corpus directory; omit --parquet-dir.')
        execute(['scripts/data_download.py', '--max_train_files', '23', '--workers', '8'])
    if not args.dry_run and not args.download:
        raw = Path(args.parquet_dir) if args.parquet_dir else ROOT / 'data/financial-english-source-corpus/raw'
        if not list(raw.glob('*.parquet')):
            raise ValueError('Raw corpus missing. Use --download or --parquet-dir.')
    for size, name in experiments:
        if not args.dry_run and not args.resume:
            experiment = Experiment(name)
            if (experiment.path / 'registry.json').exists() and any(experiment.registry()['runs'].values()):
                raise ValueError(f'{name} already has attempts. Use --resume or a new --experiment-prefix.')
        command = ['scripts/experiment.py', 'init', name, '--size', size, '--models', *args.models, '--reuse']
        if args.smoke:
            command += ['--smoke']
        if args.parquet_dir:
            command += ['--parquet-dir', str(Path(args.parquet_dir).resolve())]
        execute(command)
    for _, name in experiments:
        execute(['scripts/experiment.py', 'freeze', name])
    for _, name in experiments:
        execute(['scripts/experiment.py', 'prepare', name, '--reuse'])
    for _, name in experiments:
        for model in args.models:
            batch = args.scratch_batch_size if model == 'scratch' and args.scratch_batch_size is not None else args.batch_size
            accum = args.scratch_grad_accum if model == 'scratch' and args.scratch_grad_accum is not None else args.grad_accum
            command = ['scripts/experiment.py', 'train', name, '--model', model, '--device', args.device,
                       '--batch-size', str(batch), '--grad-accum', str(accum), '--nproc', str(args.gpus)]
            if args.resume:
                command += ['--resume-pending']
            if model == 'scratch':
                for option in ['steps', 'eval_every', 'checkpoint_every', 'final_eval_iters', 'eval_iters']:
                    value = getattr(args, f'scratch_{option}')
                    if value is not None:
                        command += [f'--{option.replace("_", "-")}', str(value)]
            if args.smoke:
                command += ['--steps', '2', '--eval-every', '2']
                if model == 'scratch':
                    command += ['--checkpoint-every', '1', '--final-eval-iters', '2', '--eval-iters', '2']
                else:
                    command += ['--save-every', '1', '--eval-blocks', '2']
            execute(command)
    if args.evaluate:
        for _, name in experiments:
            execute(['scripts/experiment.py', 'evaluate', name, '--device', args.device, '--context', '512'])
    print('Dry run complete. No jobs launched or files written.' if args.dry_run else 'Batch complete.', flush=True)
    print('Experiments:', ', '.join(str(ROOT / 'experiments' / name) for _, name in experiments), flush=True)


def main():
    args = parse_args()
    try:
        run_batch(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'Batch failed: {error}. Completed attempts remain in their experiment registries.') from error


if __name__ == '__main__':
    main()

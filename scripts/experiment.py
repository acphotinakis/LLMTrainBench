"""Prepare, train, select, and evaluate a named financial experiment."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import MODELS, Experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("init", "freeze", "prepare", "train", "select", "select-best", "rank", "prune", "register", "status", "evaluate", "audit-suite"):
        sub = commands.add_parser(command)
        sub.add_argument("name", help="Experiment name under experiments/.")
        if command == "init":
            sub.add_argument("--size", choices=["small", "medium", "large"], default="medium")
            sub.add_argument("--models", nargs="+", choices=list(MODELS))
            sub.add_argument("--smoke", action="store_true")
            sub.add_argument("--parquet-dir")
            sub.add_argument("--reuse", action="store_true", help="Validate and reuse an existing matching definition.")
        elif command == "prepare":
            sub.add_argument("--reuse", action="store_true", help="Verify already prepared data without rewriting it.")
        elif command == "train":
            sub.add_argument("--model", required=True, choices=list(MODELS))
            sub.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
            sub.add_argument("--steps", type=int)
            sub.add_argument("--batch-size", type=int)
            sub.add_argument("--grad-accum", type=int)
            sub.add_argument("--nproc", type=int, default=1)
            resuming = sub.add_mutually_exclusive_group()
            resuming.add_argument("--resume", help="Resume a registered incomplete attempt ID.")
            resuming.add_argument("--resume-pending", action="store_true", help="Skip completed work or resume the newest incomplete attempt.")
            for flag in ("eval-every", "checkpoint-every", "final-eval-iters", "eval-iters", "eval-blocks", "save-every"):
                sub.add_argument(f"--{flag}", type=int)
            sub.add_argument("--amp", action="store_true", default=None)
            sub.add_argument("--amp-dtype", choices=["bf16", "fp16"])
        elif command in {"select", "register"}:
            sub.add_argument("--model", required=True, choices=list(MODELS))
            sub.add_argument("--run", required=True, help="Attempt ID for select; completed run path for register.")
        elif command in {"rank", "select-best", "prune"}:
            sub.add_argument("--model", required=True, choices=list(MODELS))
            if command == "select-best":
                sub.add_argument("--protocol", help="Full validation protocol hash from rank; required if multiple groups exist.")
            if command == "prune":
                sub.add_argument("--keep", type=int, choices=[3, 4, 5], default=3)
                sub.add_argument("--apply", action="store_true", help="Delete artifacts only after a matching preview.")
                sub.add_argument("--plan-id", help="Exact plan_id printed by the preceding preview.")
        elif command == "evaluate":
            sub.add_argument("--models", nargs="+", choices=list(MODELS), help="Explicit subset; default requires all configured models.")
            sub.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
            sub.add_argument("--context", type=int)
            sub.add_argument('--checkpoint', choices=['best', 'final'], default='final')
            sub.add_argument('--dtype', choices=['auto', 'float32', 'bfloat16'], default='auto',
                             help='Evaluation weights dtype; auto = BF16 on BF16-capable CUDA, else FP32.')
            sub.add_argument('--suite', help='Candidate frozen suite.json; audited against every listed experiment.')
            sub.add_argument('--compare-experiments', nargs='+', help='Other experiments included in the union overlap audit.')
        elif command == 'audit-suite':
            sub.add_argument('--suite', required=True)
            sub.add_argument('--experiments', nargs='+', required=True)
            sub.add_argument('--output', required=True, help='New audit JSON; never modifies the candidate suite.')
    args = parser.parse_args(argv)
    try:
        experiment = Experiment(args.name)
        if args.command == "init":
            if args.reuse and (experiment.path / "experiment.json").exists():
                definition = experiment.definition()
                if (definition["size"] != args.size or definition.get("smoke", False) != args.smoke
                        or set(definition["models"]) != set(args.models or ["scratch", "qwen", "pythia", "smollm2"])):
                    raise ValueError("Existing experiment recipe/models differ. Choose a new experiment name.")
                if args.parquet_dir and Path(args.parquet_dir).resolve() != Path(definition["data"]["parquet_dir"]):
                    raise ValueError("Existing raw data source differs.")
                print("Reusing experiment:", experiment.path)
            else:
                print("Created experiment:", experiment.create(args.size, args.models, args.smoke, args.parquet_dir))
        elif args.command == "freeze":
            experiment.freeze()
            print("Frozen suite:", experiment.path / "suite")
        elif args.command == "prepare":
            experiment.ensure_prepared() if args.reuse else experiment.prepare()
            print("Prepared experiment:", experiment.path)
        elif args.command == "train":
            attempt = experiment.train(args.model, args.device, args.steps, args.batch_size, args.grad_accum, args.nproc,
                                       resume=args.resume, resume_pending=args.resume_pending, eval_every=args.eval_every,
                                       checkpoint_every=args.checkpoint_every, final_eval_iters=args.final_eval_iters,
                                       eval_iters=args.eval_iters, eval_blocks=args.eval_blocks, save_every=args.save_every,
                                       amp=args.amp, amp_dtype=args.amp_dtype)
            print("Completed attempt:", args.model, attempt)
        elif args.command == "select":
            experiment.select(args.model, args.run)
            print("Selected:", args.model, args.run)
        elif args.command == "register":
            print("Registered attempt:", experiment.register(args.model, args.run))
        elif args.command == "rank":
            print(json.dumps(experiment.rank_runs(args.model), indent=2))
        elif args.command == "select-best":
            print("Selected validation-best attempt:", experiment.select_best(args.model, args.protocol))
        elif args.command == "prune":
            print(json.dumps(experiment.prune(args.model, args.keep, args.apply, args.plan_id), indent=2))
        elif args.command == "status":
            print(json.dumps(experiment.registry(), indent=2))
        elif args.command == 'audit-suite':
            from src.run_artifacts import write_json
            from src.shared_suite import audit_shared_suite
            names = sorted({args.name, *args.experiments})
            output = Path(args.output)
            if output.exists():
                raise ValueError('Audit output already exists; choose a new file.')
            audit = audit_shared_suite(args.suite, [Experiment(name) for name in names])
            write_json(output, audit)
            print('Audited shared suite:', output)
        else:
            if args.context is not None and args.context < 1:
                raise ValueError("Context must be positive.")
            experiment.evaluate(args.models, args.device, args.context, checkpoint=args.checkpoint,
                                suite=args.suite, compare_experiments=args.compare_experiments, dtype=args.dtype)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

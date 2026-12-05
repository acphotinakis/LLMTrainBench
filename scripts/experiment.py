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
    for command in ("init", "prepare", "train", "select", "select-best", "rank", "prune", "register", "status", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("name", help="Experiment name under experiments/.")
        if command == "init":
            sub.add_argument("--size", choices=["small", "medium", "large"], default="medium")
            sub.add_argument("--models", nargs="+", choices=list(MODELS))
        elif command == "train":
            sub.add_argument("--model", required=True, choices=list(MODELS))
            sub.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
            sub.add_argument("--steps", type=int)
            sub.add_argument("--batch-size", type=int)
            sub.add_argument("--grad-accum", type=int)
            sub.add_argument("--nproc", type=int, default=1)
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
    args = parser.parse_args(argv)
    try:
        experiment = Experiment(args.name)
        if args.command == "init":
            print("Created experiment:", experiment.create(args.size, args.models))
        elif args.command == "prepare":
            experiment.prepare()
            print("Prepared experiment:", experiment.path)
        elif args.command == "train":
            attempt = experiment.train(args.model, args.device, args.steps, args.batch_size, args.grad_accum, args.nproc)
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
        else:
            if args.context is not None and args.context < 1:
                raise ValueError("Context must be positive.")
            experiment.evaluate(args.models, args.device, args.context)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

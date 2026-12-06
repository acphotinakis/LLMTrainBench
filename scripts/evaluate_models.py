import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.financial_eval import evaluate_runs, load_runs, suite_digest


def main():
    parser = argparse.ArgumentParser(description="Evaluate local PEFT and scratch run directories.")
    parser.add_argument("--runs", required=True, help="JSON object mapping model labels to local run directories.")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    parser.add_argument("--output-root", default="llm_flow_evaluation/results")
    args = parser.parse_args()
    suite = Path(args.suite)
    frozen = json.loads((suite.parent / "freeze.json").read_text())
    if suite_digest(json.loads(suite.read_text())) != frozen["suite_sha256"]:
        raise ValueError("Frozen evaluation suite was modified.")
    runs, excluded = load_runs(json.loads(Path(args.runs).read_text()), checkpoint=args.checkpoint)
    output = Path(args.output_root) / datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S_%f")
    evaluate_runs(runs, suite, output, excluded, args.context, args.device)
    print("Saved evaluation:", output)


if __name__ == "__main__":
    main()

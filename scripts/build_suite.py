"""Build an immutable held-out pilot suite for explicit training runs."""

import argparse
import hashlib
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.financial_eval import audit_suite, build_suite, load_runs, suite_digest
from src.run_artifacts import apply_json_defaults, write_json


def local_parquet_rows(directory, expected_revision):
    from src.training_data import parquet_rows

    paths = sorted(Path(directory).glob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet shards in {directory}")
    revision = suite_digest([{"name": p.name, "size": p.stat().st_size} for p in paths])
    if revision != expected_revision:
        raise ValueError("Parquet source fingerprint differs from the selected training runs.")
    return parquet_rows(directory, seed=1729, buffer_size=10000)


def freeze_suite(rows, excluded, dataset_sha, destination, documents=20, questions=20, sources=None):
    destination = Path(destination)
    if destination.exists():
        suite = json.loads((destination / "suite.json").read_text())
        frozen = json.loads((destination / "freeze.json").read_text())
        if suite_digest(suite) != frozen["suite_sha256"]:
            raise ValueError("Frozen suite changed; restore it or choose a new destination.")
        if (suite["dataset_sha"] != dataset_sha or len(suite["documents"]) != documents
                or len(suite["questions"]) != questions):
            raise ValueError("Suite revision/counts differ; choose a new destination.")
        if suite.get("sources") != (sorted(set(sources)) if sources is not None else None):
            raise ValueError("Suite sources differ; choose a new destination.")
        audit_suite(suite, excluded)
        return destination / "suite.json"
    suite = build_suite(rows, excluded, dataset_sha, documents, questions, sources=sources)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".suite-", dir=destination.parent))
    try:
        write_json(temporary / "suite.json", suite)
        write_json(temporary / "freeze.json", {
            "suite_sha256": suite_digest(suite), "dataset_sha": dataset_sha,
            "excluded_hashes_sha256": hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest(),
        })
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination / "suite.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="JSON defaults; explicit CLI flags override them.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", default=None, help="Same explicit run manifest used for evaluation.")
    mode.add_argument('--experiments', nargs='+', help='Build/audit against the union of these prepared named experiments.')
    mode.add_argument("--bootstrap", action="store_true", help="Freeze a local Parquet holdout before any training; requires --parquet-dir.")
    parser.add_argument("--output-dir", default=None, help="New suite folder, or an existing frozen suite to audit.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-jsonl", help="Local raw records with a source text field; use the runs' source revision.")
    source.add_argument("--parquet-dir", help="Raw Parquet directory; its fingerprint must match training.")
    parser.add_argument("--documents", type=int, default=20)
    parser.add_argument("--questions", type=int, default=20)
    parser.add_argument("--scan-rows", type=int, default=100000)
    parser.add_argument("--sources", nargs="+", default=None,
                        help="Only use rows whose raw 'dataset' label is listed (e.g. 10k bloomberg_financial_news); "
                             "documents and questions are split evenly across them.")
    apply_json_defaults(parser, argv)
    args = parser.parse_args(argv)
    if sum(bool(value) for value in (args.runs, args.bootstrap, args.experiments)) != 1:
        parser.error("Specify exactly one of --runs, --bootstrap, or --experiments.")
    if not args.output_dir:
        parser.error("--output-dir is required.")
    if args.scan_rows < 1 or not 1 <= args.questions <= args.documents:
        parser.error("Require scan-rows > 0 and 1 <= questions <= documents.")
    if args.bootstrap:
        if not args.parquet_dir:
            parser.error("--bootstrap requires --parquet-dir. Use --runs to audit existing training runs.")
        paths = sorted(Path(args.parquet_dir).glob("*.parquet"))
        dataset_sha = suite_digest([{"name": p.name, "size": p.stat().st_size} for p in paths])
        runs = [{"dataset_id": str(Path(args.parquet_dir).resolve()), "dataset_sha": dataset_sha}]
        excluded = set()
        print("Bootstrap holdout: prepare all training samples AFTER freezing this suite.")
    elif args.experiments:
        from src.experiments import Experiment
        from src.shared_suite import experiment_union
        excluded, _, source_identity = experiment_union([Experiment(name) for name in args.experiments])
        dataset_sha = source_identity[1]
        runs = [{'dataset_id': source_identity[0], 'dataset_sha': dataset_sha}]
    else:
        runs, excluded = load_runs(json.loads(Path(args.runs).read_text()))
        dataset_sha = runs[0]["dataset_sha"]
    if Path(args.output_dir).exists():
        rows = ()
    elif args.source_jsonl:
        if not Path(args.source_jsonl).is_file():
            parser.error(f"Source JSONL does not exist: {args.source_jsonl}. Use --parquet-dir for raw corpus shards.")
        def records():
            with Path(args.source_jsonl).open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        rows = records()
    elif args.parquet_dir or Path(runs[0]["dataset_id"]).is_dir():
        try:
            rows = local_parquet_rows(args.parquet_dir or runs[0]["dataset_id"], dataset_sha)
        except ValueError as error:
            parser.error(str(error))
    else:
        import re

        from datasets import load_dataset

        if not re.fullmatch(r"[0-9a-f]{40}", dataset_sha):
            parser.error("Local source fingerprints require --source-jsonl; they are not Hub revisions.")
        rows = load_dataset(runs[0]["dataset_id"], revision=dataset_sha, split="train", streaming=True)
        rows = rows.shuffle(seed=1729, buffer_size=10000)
    path = freeze_suite(itertools.islice(rows, args.scan_rows), excluded, dataset_sha,
                        args.output_dir, args.documents, args.questions, args.sources)
    print("Frozen suite:", path)


if __name__ == "__main__":
    main()

import hashlib
import itertools
import json
import os
import random
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from src.financial_eval import normalize_text, normalized_hash, suite_digest
from src.run_artifacts import write_json


def evaluation_exclusions(root):
    """Load frozen document exclusions for both shared and per-experiment suites."""
    # Scoring protocol versions do not change suite identity or exclusions.
    # Both legacy and v2 evaluations must retain the same frozen document hashes.
    root = Path(root)
    if not root.exists():
        raise ValueError(f"Evaluation suite directory does not exist: {root}")
    excluded = set()
    suites = list(root.rglob("suite.json"))
    if not suites:
        raise ValueError(
            "No frozen evaluation suites found; use --allow-no-evaluation only for smoke data."
        )
    for path in suites:
        suite = json.loads(path.read_text())
        frozen = json.loads((path.parent / "freeze.json").read_text())
        if suite_digest(suite) != frozen["suite_sha256"]:
            raise ValueError(f"Evaluation suite hash mismatch: {path}")
        for doc in suite["documents"]:
            excluded.add(doc["document_sha256"])
    return excluded


def create_sample(
    rows,
    path,
    count=3000,
    eval_fraction=0.05,
    seed=42,
    excluded=None,
    source_id="local",
    source_revision="local",
    max_chars=32768,
    min_chars=80,
    settings=None,
):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if count < 2 or not 0 < eval_fraction < 0.5:
        raise ValueError("Need at least two documents and 0 < eval_fraction < 0.5.")
    excluded = set(excluded or ())
    documents, seen = [], set()
    stats = {
        "scanned": 0,
        "excluded": 0,
        "duplicates": 0,
        "invalid_or_short": 0,
        "character_capped": 0,
    }
    for row in rows:
        stats["scanned"] += 1
        value = row.get("source")
        if not isinstance(value, str):
            stats["invalid_or_short"] += 1
            continue
        full = normalize_text(value)
        text = full[:max_chars].strip()
        stats["character_capped"] += int(len(full) > max_chars)
        if len(text) < min_chars:
            stats["invalid_or_short"] += 1
            continue
        digest = normalized_hash(text)
        if digest in excluded:
            stats["excluded"] += 1
            continue
        if digest in seen:
            stats["duplicates"] += 1
            continue
        seen.add(digest)
        documents.append(
            {
                "text": text,
                "sha256": digest,
                "source_label": str(row.get("dataset", "unknown")),
            }
        )
        if len(documents) == count:
            break
    if len(documents) != count:
        raise ValueError(
            f"Only {len(documents)} usable documents of {count}; increase scan budget."
        )
    order = list(range(count))
    random.Random(seed).shuffle(order)
    validation = set(order[: max(1, round(count * eval_fraction))])
    for i, doc in enumerate(documents):
        doc["split"] = "eval" if i in validation else "train"
    stats["source_labels"] = dict(Counter(doc["source_label"] for doc in documents))
    sample = {
        "schema_version": 1,
        "source_id": source_id,
        "source_revision": source_revision,
        "settings": dict(
            count=count,
            eval_fraction=eval_fraction,
            seed=seed,
            max_chars=max_chars,
            min_chars=min_chars,
            **(settings or {}),
        ),
        "exclusion_sha256": hashlib.sha256(
            "\n".join(sorted(excluded)).encode()
        ).hexdigest(),
        "sampling": stats,
        "documents": documents,
    }
    sample["sample_sha256"] = suite_digest(sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("x"):
        try:
            if path.exists():
                raise FileExistsError(path)
            write_json(path, sample)
        finally:
            lock.unlink(missing_ok=True)
    return sample


def load_sample(path, excluded=None):
    sample = json.loads(Path(path).read_text())
    expected = sample.pop("sample_sha256")
    if suite_digest(sample) != expected:
        raise ValueError("Shared sample hash mismatch.")
    sample["sample_sha256"] = expected
    return validate_documents(sample, excluded)


def validate_documents(sample, excluded=None):
    seen = set()
    for doc in sample["documents"]:
        if doc["sha256"] != normalized_hash(doc["text"]) or doc["sha256"] in seen:
            raise ValueError("Shared sample has corrupted or duplicate documents.")
        if doc["split"] not in ("train", "eval"):
            raise ValueError("Unknown shared document split.")
        if doc["sha256"] in (excluded or set()):
            raise ValueError("Shared sample overlaps the frozen evaluation corpus.")
        seen.add(doc["sha256"])
    if not all(
        any(d["split"] == split for d in sample["documents"])
        for split in ("train", "eval")
    ):
        raise ValueError("Both document splits are required.")
    return sample


def import_colab_sample(cache_path, path, excluded):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    cached = json.loads(Path(cache_path).read_text())
    settings = cached["settings"]
    sample = {
        "schema_version": 1,
        "source_id": settings["dataset_id"],
        "source_revision": cached["dataset_sha"],
        "documents": cached["documents"],
        "sampling": cached["sampling"],
        "settings": {
            "count": len(cached["documents"]),
            "eval_fraction": settings["eval_fraction"],
            "seed": settings["seed"],
            "max_chars": settings["max_doc_chars"],
            "min_chars": settings["min_chars"],
            "shuffle_buffer": settings["shuffle_buffer"],
            "max_scanned_rows": settings["max_scanned_rows"],
        },
        "exclusion_sha256": hashlib.sha256(
            "\n".join(sorted(excluded)).encode()
        ).hexdigest(),
        "imported_cache_sha256": hashlib.sha256(
            Path(cache_path).read_bytes()
        ).hexdigest(),
    }
    sample["sample_sha256"] = suite_digest(sample)
    validate_documents(sample, excluded)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("x"):
        try:
            if path.exists():
                raise FileExistsError(path)
            write_json(path, sample)
        finally:
            lock.unlink(missing_ok=True)
    return load_sample(path, excluded)


def token_blocks(documents, encode, eos_id, block_size):
    if block_size < 2:
        raise ValueError("Block size must be at least two.")
    blocks, pending = [], []
    count = 0
    for doc in documents:
        ids = encode(doc["text"]) + [eos_id]
        count += len(ids)
        pending.extend(ids)
        usable = len(pending) // block_size * block_size
        blocks.extend(pending[i : i + block_size] for i in range(0, usable, block_size))
        pending = pending[usable:]
    if not blocks:
        raise ValueError("Not enough tokens for a complete block.")
    return blocks, {
        "tokens": count,
        "blocks": len(blocks),
        "packed_tokens": len(blocks) * block_size,
        "tail_tokens_dropped": len(pending),
        "documents": len(documents),
    }


def _encode_batch(tokenizer, texts, num_threads):
    if hasattr(tokenizer, "encode_ordinary_batch"):
        return tokenizer.encode_ordinary_batch(texts, num_threads=num_threads)
    return [tokenizer.encode_ordinary(text) for text in texts]


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _export_lock(path):
    handle = path.open("x")
    try:
        with handle:
            yield
    finally:
        path.unlink(missing_ok=True)


def export_hdf5(sample, destination, tokenizer, spec, batch_size=4096, num_threads=None):
    import h5py
    import numpy as np

    if batch_size < 1:
        raise ValueError("Tokenization batch_size must be positive.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    threads = max(1, min(16, os.cpu_count() or 1)) if num_threads is None else max(1, num_threads)
    # Stage both files before publication; the manifest is the commit marker.
    with _export_lock(destination / ".export.lock"), tempfile.TemporaryDirectory(dir=destination, prefix=".hdf5-") as temporary:
        staged = Path(temporary)
        files = {}
        for split, filename in (("train", "train.h5"), ("eval", "val.h5")):
            texts = [doc["text"] for doc in sample["documents"] if doc["split"] == split]
            with h5py.File(staged / filename, "w") as handle:
                tokens = handle.create_dataset("tokens", shape=(0,), maxshape=(None,), dtype="uint32", chunks=True)
                for start in range(0, len(texts), batch_size):
                    encoded = _encode_batch(tokenizer, texts[start:start + batch_size], threads)
                    chunk = np.concatenate([np.asarray(ids + [tokenizer.eot_token], dtype=np.uint32) for ids in encoded])
                    offset = len(tokens)
                    tokens.resize((offset + len(chunk),))
                    tokens[offset:] = chunk
                tokens.attrs["tokenizer"] = json.dumps(spec)
                tokens.attrs["vocab_size"] = tokenizer.n_vocab
                tokens.attrs["sample_sha256"] = sample["sample_sha256"]
                files[filename] = {"tokens": len(tokens)}
            files[filename]["sha256"] = _file_digest(staged / filename)
        provenance = {"sample_sha256": sample["sample_sha256"], "source_id": sample["source_id"],
                      "source_revision": sample["source_revision"], "tokenizer": spec,
                      "vocab_size": tokenizer.n_vocab, "files": files}
        marker = destination / "data_provenance.json"
        marker.unlink(missing_ok=True)
        for filename in files:
            os.replace(staged / filename, destination / filename)
        write_json(marker, provenance)


def parquet_rows(directory, seed=42, buffer_size=10000):
    import pyarrow.parquet as pq

    paths = sorted(Path(directory).glob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet shards in {directory}")
    random.Random(seed).shuffle(paths)
    rng, buffer = random.Random(seed), []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                if len(buffer) < buffer_size:
                    buffer.append(row)
                else:
                    index = rng.randrange(len(buffer))
                    yield buffer[index]
                    buffer[index] = row
    rng.shuffle(buffer)
    yield from buffer

def _hdf5_outputs_ready(destination, sample_sha256):
    import h5py
    import numpy as np

    destination = Path(destination)
    try:
        provenance = json.loads((destination / "data_provenance.json").read_text())
        if provenance["sample_sha256"] != sample_sha256:
            return False
        for filename in ("train.h5", "val.h5"):
            info = provenance["files"][filename]
            path = destination / filename
            if _file_digest(path) != info["sha256"]:
                return False
            with h5py.File(path) as handle:
                tokens = handle["tokens"]
                if (tokens.ndim != 1 or tokens.dtype != np.dtype("uint32") or len(tokens) != info["tokens"]
                        or not len(tokens) or tokens.attrs["sample_sha256"] != sample_sha256
                        or tokens.attrs["vocab_size"] != provenance["vocab_size"]
                        or json.loads(tokens.attrs["tokenizer"]) != provenance["tokenizer"]):
                    return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def export_jsonl(sample, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with _export_lock(destination / ".jsonl.lock"):
        _export_jsonl(sample, destination)


def _export_jsonl(sample, destination):
    marker = destination / "jsonl_provenance.json"
    try:
        existing = json.loads(marker.read_text())
        if existing["sample_sha256"] == sample["sample_sha256"] and all(
            _file_digest(destination / filename) == existing["files"][filename]
            for filename in ("train.jsonl", "valid.jsonl")
        ):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    with tempfile.TemporaryDirectory(dir=destination, prefix=".jsonl-") as temporary:
        staged = Path(temporary)
        files = {}
        for split, filename in (("train", "train.jsonl"), ("eval", "valid.jsonl")):
            with (staged / filename).open("w") as handle:
                for doc in sample["documents"]:
                    if doc["split"] == split:
                        handle.write(json.dumps({"text": doc["text"]}, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            files[filename] = _file_digest(staged / filename)
        marker.unlink(missing_ok=True)
        for filename in files:
            os.replace(staged / filename, destination / filename)
        write_json(marker, {"sample_sha256": sample["sample_sha256"], "files": files})


def preparation_main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare immutable financial document splits for local training."
    )
    parser.add_argument(
        "--config", default=None, help="JSON defaults; explicit CLI flags override them."
    )
    parser.add_argument(
        "--parquet-dir", default="data/financial-english-source-corpus/raw"
    )
    parser.add_argument("--sample", default="data/shared/financial_sample_30k_v1.json")
    parser.add_argument(
        "--import-colab-cache",
        default=None,
        help="Import the notebook shared-cache JSON, preserving membership.",
    )
    parser.add_argument("--sample-docs", type=int, default=30000)
    parser.add_argument("--max-scanned-rows", type=int, default=300000)
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-root", default="llm_flow_evaluation/suites")
    parser.add_argument("--allow-no-evaluation", action="store_true")
    parser.add_argument("--hdf5-dir", default=None)
    from src.run_artifacts import apply_json_defaults

    apply_json_defaults(parser)
    args = parser.parse_args()
    if (
        args.sample_docs < 2
        or args.shuffle_buffer < 1
        or args.max_scanned_rows < args.sample_docs
    ):
        parser.error(
            "Require sample-docs >= 2, shuffle-buffer >= 1, and max-scanned-rows >= sample-docs."
        )
    excluded = (
        set()
        if args.allow_no_evaluation
        else evaluation_exclusions(args.evaluation_root)
    )
    if args.import_colab_cache:
        sample = import_colab_sample(args.import_colab_cache, args.sample, excluded)
    elif Path(args.sample).exists():
        sample = load_sample(args.sample, excluded)
        for key, value in {
            "count": args.sample_docs,
            "seed": args.seed,
            "eval_fraction": args.eval_fraction,
            "shuffle_buffer": args.shuffle_buffer,
            "max_scanned_rows": args.max_scanned_rows,
        }.items():
            if sample["settings"][key] != value:
                raise ValueError(
                    "Existing sample settings differ; choose a new sample filename."
                )
    else:
        paths = sorted(Path(args.parquet_dir).glob("*.parquet"))
        source_revision = suite_digest(
            [{"name": p.name, "size": p.stat().st_size} for p in paths]
        )
        sample = create_sample(
            itertools.islice(
                parquet_rows(args.parquet_dir, args.seed, args.shuffle_buffer),
                args.max_scanned_rows,
            ),
            args.sample,
            count=args.sample_docs,
            eval_fraction=args.eval_fraction,
            seed=args.seed,
            excluded=excluded,
            source_id=str(Path(args.parquet_dir).resolve()),
            source_revision=source_revision,
            settings={
                "shuffle_buffer": args.shuffle_buffer,
                "max_scanned_rows": args.max_scanned_rows,
            },
        )
    output = Path(args.sample).with_suffix("")
    export_jsonl(sample, output)
    if args.hdf5_dir and not _hdf5_outputs_ready(args.hdf5_dir, sample["sample_sha256"]):
        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec

        export_hdf5(
            sample,
            args.hdf5_dir,
            tokenizer_from_spec(DEFAULT_TOKENIZER),
            DEFAULT_TOKENIZER,
        )
    print(
        json.dumps(
            {
                "sample": args.sample,
                "sha256": sample["sample_sha256"],
                "documents": len(sample["documents"]),
                "jsonl_dir": str(output),
            },
            indent=2,
        )
    )

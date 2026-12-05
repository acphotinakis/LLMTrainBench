import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import h5py

from src.run_artifacts import RunArtifacts
from src.training_data import evaluation_exclusions, load_sample


def setup_scratch_run(args, config):
    sample = None
    if args.data_sample:
        excluded = set() if args.allow_no_evaluation else evaluation_exclusions(args.evaluation_root)
        sample = load_sample(args.data_sample, excluded)
        for field in ("train_path", "dev_path"):
            with h5py.File(config[field]) as handle:
                if handle["tokens"].attrs.get("sample_sha256") != sample["sample_sha256"]:
                    raise ValueError("HDF5 files do not belong to the requested shared sample.")
    root = Path(args.run_root or f"runs/scratch_{config.get('arch', 'classic')}")
    if args.resume:
        if args.resume == "latest":
            paths = sorted(root.glob("run_*/checkpoints/checkpoint_step_*.pt"))
            if not paths:
                raise ValueError("No scratch run checkpoint found. Pass an explicit --resume path for legacy checkpoints.")
            args.resume = str(paths[-1])
        checkpoint = Path(args.resume).resolve()
        run_path = checkpoint.parent.parent
        if (run_path / "run_config.json").is_file():
            run = RunArtifacts(run_path)
            stored = json.loads((run.path / "run_config.json").read_text())
            for key in ("arch", "n_embed", "n_head", "n_blocks", "context_length", "vocab_size", "t_batch_size", "t_context_length", "grad_accum_steps"):
                if stored["config"].get(key, 1) != config.get(key, 1):
                    raise ValueError(f"Scratch resume configuration differs: {key}")
            if stored.get("shared_sample_sha256") != (sample["sample_sha256"] if sample else None):
                raise ValueError("Scratch resume sample differs.")
            if sample is None:
                for key in ("train_path", "dev_path"):
                    if Path(stored["config"][key]).resolve() != Path(config[key]).resolve():
                        raise ValueError("Scratch resume data paths differ.")
        else:
            raise ValueError("Legacy checkpoint lacks run provenance. Use the original trainer revision to resume it.")
    else:
        metadata = {"kind": "scratch", "backend": "custom_pytorch", "config": dict(config),
                    "provenance": "document_hashes" if sample else "unavailable",
                    "shared_sample_sha256": sample["sample_sha256"] if sample else None,
                    "DATASET_ID": sample["source_id"] if sample else "legacy_hdf5",
                    "dataset_sha": sample["source_revision"] if sample else None}
        run = RunArtifacts.create(root, metadata, args.run_name)
        if sample:
            run.provenance(sample)
        else:
            run.write("split_manifest.json", {"train": [], "eval": [],
                                               "provenance": "unavailable; not eligible for contamination-audited evaluation"})
    config["run_dir"] = str(run.path)
    config["token_counts"] = {"training_input_tokens": 0, "supervised_targets": 0,
                               "evaluation_input_tokens": 0, "optimizer_steps": 0, "training_seconds": 0.0}
    args.checkpoint_dir = str(run.path / "checkpoints")
    config["t_out_path"] = str(run.path / "model" / "model.pt")
    if args.checkpoint_every is None and not config.get("t_checkpoint_steps"):
        args.checkpoint_every = 100
    stats = {}
    for split, field in (("train", "train_path"), ("eval", "dev_path")):
        with h5py.File(config[field]) as handle:
            stats[split] = {"tokens": len(handle["tokens"]), "path": str(Path(config[field]).resolve())}
    run.write("data_stats.json", {**stats, "tokenizer": config["tokenizer"],
                                   "sampling": sample["sampling"] if sample else None})
    (run.path / "model").mkdir(exist_ok=True)
    return run


def finish_scratch_run(run, config, train_loss, dev_loss, elapsed, validation_steps=None):
    baseline = json.loads((run.path / "baseline_metrics.json").read_text())
    run.write("metrics.json", {"baseline": baseline,
                                "adapted": {"train_loss": train_loss, "eval_loss": dev_loss,
                                            "eval_perplexity": math.exp(dev_loss) if dev_loss < 700 else None},
                                "loss_change": dev_loss - baseline["eval_loss"],
                                "training": {**config["token_counts"], "run_wall_seconds": elapsed},
                                "validation_protocol": None if validation_steps is None else {
                                    "method": "fixed_seed_hdf5_v1", "seed": 1729,
                                    "batches": validation_steps, "batch_size": config["t_batch_size"],
                                    "context": config["t_context_length"],
                                    "world_size": config.get("world_size", 1),
                                    "dtype": "float32",
                                    "model_dimensions": {key: config.get(key) for key in
                                                         ("arch", "n_embed", "n_head", "n_blocks", "context_length", "vocab_size")},
                                    "device": config["device"].split(":")[0],
                                }})
    run.write("token_counts.json", config["token_counts"])
    run.write("model/config.json", config)
    run.write("model/tokenizer_spec.json", config["tokenizer"])
    run.write("model/run_config.json", json.loads((run.path / "run_config.json").read_text()))
    run.status("complete")


def export_checkpoint(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

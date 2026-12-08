"""Named financial experiments with explicit, persistent run selection."""

import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from src.financial_eval import audit_suite, evaluate_runs, load_runs, suite_digest
from src.run_artifacts import write_json
from src.run_retention import validation_summary
from src.training_data import evaluation_exclusions, load_sample

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT_ENV = "LLM_FLOW_SOURCE_ROOT"
MODELS = {"scratch": None, "qwen": "qwen25_15b", "qwen05b": "qwen25_05b",
          "pythia": "pythia_410m", "smollm2": "smollm2_360m"}


def stamp():
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


def read(path):
    return json.loads(Path(path).read_text())


def relocate(value, source_root=None, target_root=ROOT):
    """Map absolute paths recorded under another machine's checkout onto this one.

    Experiments record absolute paths (e.g. ``/home/<user>/llm_flow/experiments/...``). Set
    ``LLM_FLOW_SOURCE_ROOT`` to that recorded checkout root to evaluate the same experiments from a
    different machine; files on disk are never rewritten, so their fingerprints stay valid.
    """
    source_root = os.environ.get(SOURCE_ROOT_ENV) if source_root is None else source_root
    if not source_root:
        return value
    source, target = str(Path(source_root)), str(Path(target_root))

    def convert(item):
        if isinstance(item, str) and (item == source or item.startswith(source + "/")):
            return target + item[len(source):]
        if isinstance(item, dict):
            return {key: convert(entry) for key, entry in item.items()}
        if isinstance(item, list):
            return [convert(entry) for entry in item]
        return item

    return convert(value)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def exclusive(path):
    try:
        handle = Path(path).open("x")  # noqa: SIM115 - acquired before yielding the lock
    except FileExistsError as error:
        raise ValueError(f"Operation already in progress ({path}); inspect stale locks after a crash.") from error
    try:
        with handle:
            yield
    finally:
        Path(path).unlink(missing_ok=True)


@contextmanager
def preservation_lock():
    root = ROOT / "experiments"
    root.mkdir(parents=True, exist_ok=True)
    with training_lease(root / ".preservation.lock", wait=True):
        yield


@contextmanager
def training_lease(path, wait=False):
    """Kernel-owned lease: released on process exit, even after SIGKILL."""
    with path.open("a+") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                handle.write(" ")
                handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except OSError as error:
            raise ValueError("This model already has an active training process.") from error
        try:
            yield handle
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class Experiment:
    def __init__(self, name, directory=None):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError("Experiment name must contain only letters, digits, underscores, and hyphens.")
        self.name = name
        self.path = Path(directory).resolve() if directory else ROOT / "experiments" / name

    def definition(self):
        return relocate(read(self.path / "experiment.json"))

    def registry(self):
        return relocate(read(self.path / "registry.json"))

    def _write_registry(self, registry):
        if os.environ.get(SOURCE_ROOT_ENV):
            raise ValueError(f"{SOURCE_ROOT_ENV} is set: registry paths are relocated for evaluation only; "
                             "unset it before training, selecting, registering, or pruning.")
        write_json(self.path / "registry.json", registry)

    def create(self, size="medium", models=None, smoke=False, parquet_dir=None):
        models = models if models is not None else ["scratch", "qwen", "pythia", "smollm2"]
        if size not in {"small", "medium", "large"} or not models or len(set(models)) != len(models) or set(models) - MODELS.keys():
            raise ValueError("Choose small/medium/large and unique supported model names.")
        data = read(ROOT / f"configs/data/{size}.json")
        data.update(parquet_dir=str((ROOT / data["parquet_dir"]).resolve()),
                    sample=str(self.path / "data/sample.json"),
                    hdf5_dir=str(self.path / "data/hdf5"), evaluation_root=str(self.path / "holdouts"))
        if parquet_dir is not None:
            data["parquet_dir"] = str(Path(parquet_dir).resolve())
        suite = read(ROOT / f"configs/suites/{size}.json")
        suite.update(parquet_dir=data["parquet_dir"], output_dir=str(self.path / "suite"))
        configs = {}
        for model in models:
            if model == "scratch":
                config = read(ROOT / f"configs/scratch/{size}.json")
                config.update(train_path=str(self.path / "data/hdf5/train.h5"),
                              dev_path=str(self.path / "data/hdf5/val.h5"), data_sample=data["sample"],
                              run_root=str(self.path / "runs/scratch"),
                              set=["context_length=512", "t_context_length=512"])
            else:
                config = read(ROOT / f"configs/experiments/{size}/{MODELS[model]}.json")
                config.update(sample=data["sample"], output_dir=str(self.path / f"runs/{model}"))
            config["evaluation_root"] = data["evaluation_root"]
            configs[model] = config
        if smoke:
            data.update(sample_docs=20, eval_fraction=0.2, max_scanned_rows=10000, shuffle_buffer=32)
            suite.update(documents=2, questions=2, scan_rows=10000)
            for model, config in configs.items():
                config.update(batch_size=1, grad_accum=1, eval_every=2)
                if model == "scratch":
                    config.update(preset="tiny", steps=2, checkpoint_every=1, final_eval_iters=2,
                                  set=["context_length=512", "t_context_length=16", "n_embed=16", "n_head=2", "n_blocks=1", "t_eval_iters=2"])
                else:
                    config.pop("epochs", None)
                    config.update(max_steps=2, block_size=64, eval_blocks=2, save_every=1, lora_r=2, lora_alpha=4)
        self.path.mkdir(parents=True, exist_ok=False)
        write_json(self.path / "experiment.json", {"schema_version": 1, "name": self.name,
                   "size": size, "smoke": smoke, "created": stamp(), "data": data, "suite": suite,
                   "models": configs, "evaluation_context": 512})
        write_json(self.path / "registry.json", {"schema_version": 1, "runs": {m: {} for m in models}, "selected_runs": {}})
        return self.path

    def freeze(self):
        with exclusive(self.path / ".prepare.lock"):
            if (self.path / "prepared.json").exists() or any(self.registry()["runs"].values()):
                self.prepared()
                return
            config_path = self.path / "suite_config.json"
            write_json(config_path, self.definition()["suite"])
            self.execute(["scripts/build_suite.py", "--config", str(config_path)])

    def ensure_prepared(self):
        if (self.path / "prepared.json").is_file():
            self.prepared()
            excluded = set()
            for path in self.suite_sources():
                suite = read(path)
                if suite_digest(suite) != read(path.parent / "freeze.json")["suite_sha256"]:
                    raise ValueError(f"Frozen suite was modified: {path}")
                excluded.update(doc["document_sha256"] for doc in suite["documents"])
            load_sample(self.definition()["data"]["sample"], excluded)
        else:
            self.prepare()

    def suite_sources(self):
        paths = list((ROOT / "llm_flow_evaluation/suites").glob("*/suite.json"))
        paths += list((ROOT / "experiments").glob("*/suite/suite.json"))
        paths.append(self.path / "suite/suite.json")
        return sorted(set(paths))

    def prepare(self):
        definition = self.definition()
        with exclusive(self.path / ".prepare.lock"):
            with exclusive(self.path / ".registry.lock"):
                if any(self.registry()["runs"].values()):
                    raise ValueError("Preparation is frozen after attempts are registered. Create a new experiment to change data.")
            suite_config = self.path / "suite_config.json"
            write_json(suite_config, definition["suite"])
            self.execute(["scripts/build_suite.py", "--config", str(suite_config)])
            # Include legacy and other experiments' frozen suites in sampling exclusions.
            for path in self.suite_sources():
                frozen = read(path.parent / "freeze.json")
                if suite_digest(read(path)) != frozen["suite_sha256"]:
                    raise ValueError(f"Frozen suite was modified: {path}")
                destination = self.path / "holdouts" / frozen["suite_sha256"]
                destination.mkdir(parents=True, exist_ok=True)
                for filename in ("suite.json", "freeze.json"):
                    shutil.copyfile(path.parent / filename, destination / filename)
            data_config = self.path / "data_config.json"
            write_json(data_config, definition["data"])
            self.execute(["scripts/prepare_data.py", "--config", str(data_config)])
            sample = load_sample(definition["data"]["sample"], evaluation_exclusions(self.path / "holdouts"))
            write_json(self.path / "prepared.json", {"sample_sha256": sample["sample_sha256"],
                       "suite_sha256": suite_digest(read(self.path / "suite/suite.json")),
                       "experiment_sha256": fingerprint(self.path / "experiment.json")})

    @staticmethod
    def execute(args, nproc=1, lease_fd=None):
        prefix = [sys.executable, "-u"]
        if nproc > 1:
            prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc-per-node={nproc}"]
        print("Launching:", " ".join(prefix + args), flush=True)
        inherited = {"pass_fds": (lease_fd,)} if lease_fd is not None and os.name != "nt" else {}
        result = subprocess.run(prefix + args, cwd=ROOT, check=False, **inherited)
        if result.returncode:
            raise RuntimeError(f"Process failed with exit code {result.returncode}; inspect the training/preparation log.")

    def prepared(self):
        recorded = read(self.path / "prepared.json")
        definition = self.definition()
        sample = load_sample(definition["data"]["sample"], evaluation_exclusions(self.path / "holdouts"))
        suite = read(self.path / "suite/suite.json")
        if (sample["sample_sha256"] != recorded["sample_sha256"] or suite_digest(suite) != recorded["suite_sha256"]
                or read(self.path / "suite/freeze.json")["suite_sha256"] != recorded["suite_sha256"]
                or fingerprint(self.path / "experiment.json") != recorded["experiment_sha256"]):
            raise ValueError("Experiment sample or suite changed after preparation.")
        return recorded

    def reserve(self, model, config, nproc=1):
        if model not in self.definition()["models"]:
            raise ValueError(f"Unknown model: {model}")
        with exclusive(self.path / ".registry.lock"):
            if (self.path / ".prepare.lock").exists():
                raise ValueError("Experiment preparation is running.")
            registry = self.registry()
            attempts = registry["runs"][model]
            if any(a["status"] == "running" for a in attempts.values()):
                raise ValueError(f"{model} already has a running attempt.")
            number = max((int(a.split("_")[1]) for a in attempts), default=0) + 1
            attempt = f"attempt_{number:03d}"
            config_path = self.path / "attempt_configs" / model / f"{attempt}.json"
            config = {**config, "run_name": attempt}
            write_json(config_path, config)
            attempts[attempt] = {"status": "running", "path": str(self.path / "runs" / model / attempt),
                                 "created": stamp(), "config_path": str(config_path), "nproc": nproc}
            self._write_registry(registry)
        return attempt

    def validate_run(self, model, path):
        path = Path(path)
        if not (path / "run_status.json").is_file() or read(path / "run_status.json").get("status") != "complete":
            raise ValueError(f"Run is not complete: {path}")
        load_runs({model: str(path)})
        config = read(path / "run_config.json")
        expected = self.definition()["models"][model]
        sample_hash = self.prepared()["sample_sha256"]
        if config.get("shared_sample_sha256") != sample_hash:
            raise ValueError("Run does not use this experiment's document sample.")
        if model == "scratch":
            if config.get("kind") != "scratch":
                raise ValueError("Expected a scratch run.")
        elif config.get("MODEL_ID") != expected["model_id"]:
            raise ValueError("Run base model differs from the experiment definition.")

    def finish(self, model, attempt, status, error=None):
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            registry = self.registry()
            entry = registry["runs"][model][attempt]
            if status == "complete":
                self.validate_run(model, entry["path"])
            entry.update(status=status, finished=stamp(), error=error)
            if status == "complete" and model not in registry["selected_runs"]:
                registry["selected_runs"][model] = attempt
                registry.setdefault("selection_reasons", {})[model] = {"method": "first_success", "attempt": attempt, "selected": stamp()}
            self._write_registry(registry)

    def checkpoint(self, model, entry):
        from src.checkpoint import load_checkpoint

        root = Path(entry["path"])
        if model == "scratch":
            paths = sorted((root / "checkpoints").glob("checkpoint_step_*.pt"), reverse=True)
            for path in paths:
                try:
                    payload = load_checkpoint(path, "cpu")
                    if isinstance(payload, dict) and all(key in payload for key in ("model_state_dict", "optimizer_state_dict", "config", "step")):
                        return path
                except (OSError, ValueError, RuntimeError, EOFError, KeyError, TypeError, pickle.UnpicklingError):
                    continue
        else:
            from safetensors import SafetensorError, safe_open

            paths = sorted((root / "checkpoints").glob("checkpoint-*"),
                           key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
                           reverse=True)
            for path in paths:
                try:
                    required = ["trainer_state.json", "adapter_config.json", "adapter_model.safetensors",
                                "optimizer.pt", "scheduler.pt", "token_counts.json"]
                    rng_paths = list(path.glob("rng_state*.pth"))
                    if (all((path / name).is_file() and (path / name).stat().st_size for name in required)
                            and rng_paths and all(p.is_file() and p.stat().st_size for p in rng_paths)):
                        step = read(path / "trainer_state.json")["global_step"]
                        counts = read(path / "token_counts.json")
                        if step < 1 or step != int(path.name.split("-")[-1]) or counts["optimizer_steps"] != step:
                            continue
                        if not all(isinstance(counts[key], int) and counts[key] >= 0 for key in
                                   ("training_input_tokens", "supervised_targets", "evaluation_input_tokens")):
                            continue
                        with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu"):
                            pass
                        for state_file in [path / "optimizer.pt", path / "scheduler.pt", *rng_paths]:
                            load_checkpoint(state_file, "cpu")
                        return path
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError, SafetensorError):
                    continue
        return None

    def train(self, model, device=None, steps=None, batch_size=None, grad_accum=None, nproc=1,
              *, resume=None, resume_pending=False, eval_every=None, checkpoint_every=None,
              final_eval_iters=None, eval_iters=None, eval_blocks=None, save_every=None,
              amp=None, amp_dtype=None):
        self.prepared()
        definition = self.definition()
        if model not in definition["models"] or nproc < 1:
            raise ValueError("Unknown model or invalid process count.")
        config = dict(definition["models"][model])
        if device:
            config["device"] = device
        if nproc > 1 and config.get("device") not in {"cpu", "cuda"}:
            raise ValueError("Distributed experiments require explicit --device cuda or --device cpu.")
        for value in (steps, batch_size, grad_accum, eval_every, checkpoint_every, final_eval_iters, eval_iters, eval_blocks, save_every):
            if value is not None and value < 1:
                raise ValueError("Training counts and intervals must be positive.")
        if steps is not None:
            config["steps" if model == "scratch" else "max_steps"] = steps
            config.pop("epochs", None)
        for key, value in {"batch_size": batch_size, "grad_accum": grad_accum, "eval_every": eval_every}.items():
            if value is not None:
                config[key] = value
        if model == "scratch":
            for key, value in {"checkpoint_every": checkpoint_every, "final_eval_iters": final_eval_iters,
                               "amp": amp, "amp_dtype": amp_dtype}.items():
                if value is not None:
                    config[key] = value
            if eval_iters is not None:
                config["set"] = [s for s in config.get("set", []) if not s.startswith("t_eval_iters=")] + [f"t_eval_iters={eval_iters}"]
        else:
            if any(value is not None for value in (checkpoint_every, final_eval_iters, eval_iters, amp, amp_dtype)):
                raise ValueError("Scratch-only options cannot be passed to a PEFT model.")
            for key, value in {"eval_blocks": eval_blocks, "save_every": save_every}.items():
                if value is not None:
                    config[key] = value
        with training_lease(self.path / f".training_{model}.lock") as lease:
            attempt = None
            checkpoint = None
            entries = self.registry()["runs"][model]
            if resume or resume_pending:
                eligible = [resume] if resume else sorted(entries, key=lambda key: int(key.split("_")[-1]), reverse=True)
                for candidate in eligible:
                    if candidate not in entries:
                        raise ValueError("Unknown attempt to resume.")
                    entry = entries[candidate]
                    if entry["status"] in {"pruned", "pruning", "prune_failed"}:
                        continue
                    saved = read(entry["config_path"])
                    saved.pop("run_name", None)
                    saved_nproc = entry.get("nproc")
                    if saved_nproc is None:
                        run_config_path = Path(entry["path"]) / "run_config.json"
                        metadata = read(run_config_path) if run_config_path.is_file() else {}
                        saved_nproc = metadata.get("world_size", metadata.get("config", {}).get("world_size", 1))
                    if saved != config or saved_nproc != nproc:
                        raise ValueError("Resume settings differ from the attempt. Repeat original options or start a fresh attempt.")
                    if entry["status"] == "complete":
                        if resume:
                            raise ValueError("Completed attempts are immutable; start a new attempt instead.")
                        self.validate_run(model, entry["path"])
                        print(f"[resume] Skipping completed {self.name}/{model}/{candidate}", flush=True)
                        return candidate
                    status_path = Path(entry["path"]) / "run_status.json"
                    if status_path.is_file() and read(status_path).get("status") == "complete":
                        self.validate_run(model, entry["path"])
                        self.finish(model, candidate, "complete")
                        print(f"[resume] Recovered completed {self.name}/{model}/{candidate}", flush=True)
                        return candidate
                    if Path(entry["path"]).resolve() != self.path / "runs" / model / candidate:
                        raise ValueError("External/imported runs cannot be resumed by this experiment.")
                    if str(Path(entry["path"]).resolve()) in self.referenced_paths(include_selected=False):
                        raise ValueError("An evaluation already references this attempt; its artifacts cannot be changed.")
                    checkpoint = self.checkpoint(model, entry)
                    if checkpoint is not None:
                        attempt = candidate
                        with exclusive(self.path / ".registry.lock"):
                            registry = self.registry()
                            current = registry["runs"][model][attempt]
                            current.setdefault("resume_history", []).append({"time": stamp(), "checkpoint": str(checkpoint), "previous_status": current["status"]})
                            current.update(status="running", error=None)
                            self._write_registry(registry)
                        break
                    if resume:
                        raise ValueError("No complete checkpoint is available for this attempt.")
                    self.finish(model, candidate, "failed", "No complete checkpoint; a fresh attempt will be created.")
                    print(f"[resume] No usable checkpoint for {candidate}; starting a fresh attempt.", flush=True)
                    break
            if attempt is None:
                attempt = self.reserve(model, config, nproc)
            entry = self.registry()["runs"][model][attempt]
            try:
                script = "scripts/train_scratch.py" if model == "scratch" else "scripts/finetune_lora.py"
                args = [script, "--config", entry["config_path"]]
                if checkpoint is not None:
                    args += ["--resume", str(checkpoint)]
                self.execute(args, nproc, lease_fd=lease.fileno())
                self.finish(model, attempt, "complete")
            except BaseException as error:
                self.finish(model, attempt, "failed", str(error))
                raise
            return attempt

    def select(self, model, attempt):
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            registry = self.registry()
            entry = registry["runs"].get(model, {}).get(attempt)
            if not entry or entry["status"] != "complete":
                raise ValueError("Select a registered, complete attempt.")
            self.validate_run(model, entry["path"])
            registry["selected_runs"][model] = attempt
            registry.setdefault("selection_reasons", {})[model] = {"method": "manual", "attempt": attempt, "selected": stamp()}
            self._write_registry(registry)

    def register(self, model, path):
        """Import an existing completed run using this experiment's exact sample."""
        if model not in self.definition()["models"]:
            raise ValueError(f"Unknown model: {model}")
        path = Path(path).resolve()
        self.validate_run(model, path)
        with exclusive(self.path / ".registry.lock"):
            registry = self.registry()
            if any(a["path"] == str(path) for a in registry["runs"][model].values()):
                raise ValueError("Run is already registered.")
        attempt = self.reserve(model, {"imported_run": str(path)})
        with exclusive(self.path / ".registry.lock"):
            registry = self.registry()
            registry["runs"][model][attempt]["path"] = str(path)
            self._write_registry(registry)
        self.finish(model, attempt, "complete")
        return attempt

    def selections(self, models=None):
        registry = self.registry()
        models = list(self.definition()["models"]) if models is None else models
        if not models or len(set(models)) != len(models) or set(models) - registry["runs"].keys():
            raise ValueError("Choose a nonempty, unique subset of the experiment's models.")
        missing = [model for model in models if model not in registry["selected_runs"]]
        if missing:
            raise ValueError(f"No selected completed run for: {', '.join(missing)}. Train/select them or explicitly pass --models.")
        selected = {}
        for model in models:
            attempt = registry["selected_runs"][model]
            entry = registry["runs"][model][attempt]
            if entry["status"] != "complete":
                raise ValueError(f"Selected attempt is not complete: {model}/{attempt}")
            self.validate_run(model, entry["path"])
            selected[model] = {"attempt": attempt, "path": entry["path"]}
        return selected

    def rank_runs(self, model):
        registry = self.registry()
        if model not in registry["runs"]:
            raise ValueError(f"Unknown model: {model}")
        groups, unranked = {}, {}
        for attempt, entry in registry["runs"][model].items():
            if entry["status"] != "complete":
                continue
            try:
                self.validate_run(model, entry["path"])
                validation = validation_summary(entry["path"], model)
                groups.setdefault(validation["protocol"], []).append({"attempt": attempt, **validation})
            except (OSError, ValueError, KeyError, TypeError) as error:
                unranked[attempt] = str(error)
        for group in groups.values():
            group.sort(key=lambda row: (row["loss"], row["attempt"]))
        return {"groups": groups, "unranked": unranked}

    def select_best(self, model, protocol=None):
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            ranking = self.rank_runs(model)
            groups = ranking["groups"]
            if protocol is None:
                if len(groups) != 1:
                    raise ValueError("Choose one comparable validation protocol with --protocol; missing metrics are not ranked.")
                protocol = next(iter(groups))
            if protocol not in groups:
                raise ValueError("Unknown validation protocol.")
            best = groups[protocol][0]
            registry = self.registry()
            registry["selected_runs"][model] = best["attempt"]
            registry.setdefault("selection_reasons", {})[model] = {"method": "validation_loss", **best, "selected": stamp()}
            self._write_registry(registry)
            return best["attempt"]

    def referenced_paths(self, include_selected=True):
        """Fail closed on unreadable reference files, including legacy exports."""
        paths = set()
        if include_selected:
            for filename in (ROOT / "experiments").glob("*/registry.json"):
                registry = read(filename)
                for model, attempt in registry["selected_runs"].items():
                    paths.add(str(Path(registry["runs"][model][attempt]["path"]).resolve()))
        files = set((ROOT / "experiments").glob("*/evaluations/*/selection.json"))
        files.update((self.path / "evaluations").glob("*/selection.json"))
        for filename in files:
            for entry in read(filename)["selected_runs"].values():
                paths.add(str(Path(entry["path"]).resolve()))
        for filename in (ROOT / "llm_flow_evaluation/results").rglob("evaluation_config.json"):
            for entry in read(filename).get("runs", []):
                path = entry.get("run_dir") or (str(Path(entry["adapter"]).parent) if entry.get("adapter") else None)
                if path:
                    paths.add(str(Path(path).resolve()))
        return paths

    def prune(self, model, keep=3, apply=False, plan_id=None):
        if keep not in (3, 4, 5):
            raise ValueError("Keep must be 3, 4, or 5 per comparable validation group.")
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            ranking = self.rank_runs(model)
            registry = self.registry()
            references = self.referenced_paths()
            protected = {}
            selected = registry["selected_runs"].get(model)
            for attempt, entry in registry["runs"][model].items():
                path = Path(entry["path"])
                expected = self.path / "runs" / model / attempt
                reasons = []
                if attempt == selected:
                    reasons.append("selected")
                if str(path.resolve()) in references:
                    reasons.append("referenced by evaluation")
                if entry["status"] == "running":
                    reasons.append("running")
                if (path.resolve() != expected.resolve() or not path.resolve().is_relative_to(self.path)
                        or any(parent.is_symlink() for parent in (expected, expected.parent, expected.parent.parent))):
                    reasons.append("external or symlinked run")
                if reasons:
                    protected[attempt] = reasons
            candidates = []
            retained = []
            validation_by_attempt = {}
            for group in ranking["groups"].values():
                retained.extend(row["attempt"] for row in group[:keep])
                for row in group:
                    validation_by_attempt[row["attempt"]] = row
                candidates.extend(row["attempt"] for row in group[keep:] if row["attempt"] not in protected)
            plan = {"model": model, "keep": keep, "retained_top": sorted(retained),
                    "protected": protected, "unranked": ranking["unranked"],
                    "delete": sorted(candidates), "groups": ranking["groups"],
                    "registry_sha256": suite_digest(registry)}
            plan["plan_id"] = suite_digest(plan)
            if not apply:
                return plan
            if plan_id != plan["plan_id"]:
                raise ValueError("Preview a fresh prune plan first, then apply its exact --plan-id.")
            for attempt in candidates:
                entry = registry["runs"][model][attempt]
                # Preserve a tombstone before deleting owned artifacts; never follow external paths.
                entry.update(status="pruning", validation=validation_by_attempt[attempt], prune_plan=plan_id)
                self._write_registry(registry)
                try:
                    shutil.rmtree(entry["path"])
                    entry.update(status="pruned", pruned=stamp(), prune_reason="outside retained validation top runs")
                except OSError as error:
                    entry.update(status="prune_failed", error=str(error))
                    self._write_registry(registry)
                    raise
                self._write_registry(registry)
            return plan

    def evaluate(self, models=None, device="auto", context=None, checkpoint='final', suite=None, compare_experiments=None,
                 dtype="auto"):
        if context is not None and context < 1:
            raise ValueError("Context must be positive.")
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            prepared = self.prepared()
            selected = self.selections(models)
            manifest = {model: entry["path"] for model, entry in selected.items()}
            runs, excluded = load_runs(manifest, checkpoint=checkpoint) if checkpoint != 'final' else load_runs(manifest)
            suite_path = Path(suite).resolve() if suite else self.path / "suite/suite.json"
            shared_audit = None
            if suite or compare_experiments:
                from src.shared_suite import audit_shared_suite
                peers = {self.name: self}
                peers.update({name: Experiment(name) for name in (compare_experiments or [])})
                shared_audit = audit_shared_suite(suite_path, list(peers.values()))
            audit_suite(read(suite_path), excluded)
            snapshot = {"experiment": self.name, "created": stamp(), "selected_runs": selected,
                        "selection_reasons": {model: self.registry().get("selection_reasons", {}).get(model) for model in selected},
                        **prepared, "device": device, "context": context or self.definition()["evaluation_context"],
                        'checkpoint_choice': checkpoint, 'shared_suite_audit': shared_audit, 'dtype': dtype,
                        'checkpoints': {r['label']: r.get('selected_checkpoint') for r in runs},
                        "experiment_sha256": fingerprint(self.path / "experiment.json"), "artifact_sha256": {}}
            if shared_audit:
                snapshot['training_suite_sha256'] = prepared['suite_sha256']
                snapshot['suite_sha256'] = shared_audit['suite_sha256']
            for model, path in manifest.items():
                root = Path(path)
                artifacts = [root / "run_config.json", root / "split_manifest.json"]
                artifacts += list((root / "model").glob("*")) if model == "scratch" else list((root / "adapter").glob("*"))
                artifacts += [root / 'checkpoint_selection.json']
                selected_run = next((r for r in runs if r['label'] == model), {})
                selected_artifact = selected_run.get('checkpoint_file') or selected_run.get('adapter')
                if selected_artifact:
                    artifact = Path(selected_artifact)
                    artifacts += [artifact] if artifact.is_file() else list(artifact.rglob('*'))
                snapshot["artifact_sha256"][model] = {str(p.relative_to(root)): fingerprint(p) for p in sorted(artifacts) if p.is_file()}
            output = self.path / "evaluations" / f"eval_{stamp()}"
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "selection.json", snapshot)
            write_json(output / "runs.json", manifest)
            write_json(output / "status.json", {"status": "running"})
            if shared_audit:
                write_json(output / 'shared_suite_audit.json', shared_audit)
            shutil.copyfile(suite_path, output / "suite.json")
            shutil.copyfile(suite_path.parent / "freeze.json", output / "freeze.json")
            print("Evaluating selected attempts:", json.dumps(selected, indent=2), flush=True)
        try:
            evaluate_runs(runs, output / "suite.json", output / "results", excluded,
                          snapshot["context"], device, dtype=dtype)
            for model, files in snapshot["artifact_sha256"].items():
                for filename, digest in files.items():
                    if fingerprint(Path(manifest[model]) / filename) != digest:
                        raise ValueError("A selected model artifact changed during evaluation.")
            write_json(output / "status.json", {"status": "complete"})
        except BaseException as error:
            write_json(output / "status.json", {"status": "failed", "error": str(error)})
            raise
        print("Saved evaluation:", output, flush=True)
        return output

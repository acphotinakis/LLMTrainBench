"""Named financial experiments with explicit, persistent run selection."""

import hashlib
import json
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
MODELS = {"scratch": None, "qwen": "qwen25_15b", "qwen05b": "qwen25_05b",
          "pythia": "pythia_410m", "smollm2": "smollm2_360m"}


def stamp():
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


def read(path):
    return json.loads(Path(path).read_text())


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
    with exclusive(root / ".preservation.lock"):
        yield


class Experiment:
    def __init__(self, name, directory=None):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError("Experiment name must contain only letters, digits, underscores, and hyphens.")
        self.name = name
        self.path = Path(directory).resolve() if directory else ROOT / "experiments" / name

    def definition(self):
        return read(self.path / "experiment.json")

    def registry(self):
        return read(self.path / "registry.json")

    def create(self, size="medium", models=None):
        models = models if models is not None else ["scratch", "qwen", "pythia", "smollm2"]
        if size not in {"small", "medium", "large"} or not models or len(set(models)) != len(models) or set(models) - MODELS.keys():
            raise ValueError("Choose small/medium/large and unique supported model names.")
        data = read(ROOT / f"configs/data/{size}.json")
        data.update(parquet_dir=str((ROOT / data["parquet_dir"]).resolve()),
                    sample=str(self.path / "data/sample.json"),
                    hdf5_dir=str(self.path / "data/hdf5"), evaluation_root=str(self.path / "holdouts"))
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
        self.path.mkdir(parents=True, exist_ok=False)
        write_json(self.path / "experiment.json", {"schema_version": 1, "name": self.name,
                   "size": size, "created": stamp(), "data": data, "suite": suite,
                   "models": configs, "evaluation_context": 512})
        write_json(self.path / "registry.json", {"schema_version": 1, "runs": {m: {} for m in models}, "selected_runs": {}})
        return self.path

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
            paths = list((ROOT / "llm_flow_evaluation/suites").glob("*/suite.json"))
            paths += list((ROOT / "experiments").glob("*/suite/suite.json"))
            paths.append(self.path / "suite/suite.json")
            for path in sorted(set(paths)):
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
    def execute(args, nproc=1):
        prefix = [sys.executable, "-u"]
        if nproc > 1:
            prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc-per-node={nproc}"]
        print("Launching:", " ".join(prefix + args), flush=True)
        result = subprocess.run(prefix + args, cwd=ROOT, check=False)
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

    def reserve(self, model, config):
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
                                 "created": stamp(), "config_path": str(config_path)}
            write_json(self.path / "registry.json", registry)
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
            write_json(self.path / "registry.json", registry)

    def train(self, model, device=None, steps=None, batch_size=None, grad_accum=None, nproc=1):
        self.prepared()
        definition = self.definition()
        if model not in definition["models"] or nproc < 1:
            raise ValueError("Unknown model or invalid process count.")
        config = dict(definition["models"][model])
        if device:
            config["device"] = device
        if nproc > 1 and config.get("device") not in {"cpu", "cuda"}:
            raise ValueError("Distributed experiments require explicit --device cuda or --device cpu.")
        for value in (steps, batch_size, grad_accum):
            if value is not None and value < 1:
                raise ValueError("Steps, batch size, and accumulation must be positive.")
        if steps is not None:
            config["steps" if model == "scratch" else "max_steps"] = steps
            config.pop("epochs", None)
        if batch_size is not None:
            config["batch_size"] = batch_size
        if grad_accum is not None:
            config["grad_accum"] = grad_accum
        attempt = self.reserve(model, config)
        entry = self.registry()["runs"][model][attempt]
        # Only this orchestrator chooses output names, samples, and suite paths.
        try:
            script = "scripts/train_scratch.py" if model == "scratch" else "scripts/finetune_lora.py"
            self.execute([script, "--config", entry["config_path"]], nproc)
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
            write_json(self.path / "registry.json", registry)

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
            write_json(self.path / "registry.json", registry)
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
            write_json(self.path / "registry.json", registry)
            return best["attempt"]

    def referenced_paths(self):
        """Fail closed on unreadable reference files, including legacy exports."""
        paths = set()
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
                write_json(self.path / "registry.json", registry)
                try:
                    shutil.rmtree(entry["path"])
                    entry.update(status="pruned", pruned=stamp(), prune_reason="outside retained validation top runs")
                except OSError as error:
                    entry.update(status="prune_failed", error=str(error))
                    write_json(self.path / "registry.json", registry)
                    raise
                write_json(self.path / "registry.json", registry)
            return plan

    def evaluate(self, models=None, device="auto", context=None):
        if context is not None and context < 1:
            raise ValueError("Context must be positive.")
        with preservation_lock(), exclusive(self.path / ".registry.lock"):
            prepared = self.prepared()
            selected = self.selections(models)
            manifest = {model: entry["path"] for model, entry in selected.items()}
            runs, excluded = load_runs(manifest)
            suite_path = self.path / "suite/suite.json"
            audit_suite(read(suite_path), excluded)
            snapshot = {"experiment": self.name, "created": stamp(), "selected_runs": selected,
                        "selection_reasons": {model: self.registry().get("selection_reasons", {}).get(model) for model in selected},
                        **prepared, "device": device, "context": context or self.definition()["evaluation_context"],
                        "experiment_sha256": fingerprint(self.path / "experiment.json"), "artifact_sha256": {}}
            for model, path in manifest.items():
                root = Path(path)
                artifacts = [root / "run_config.json", root / "split_manifest.json"]
                artifacts += list((root / "model").glob("*")) if model == "scratch" else list((root / "adapter").glob("*"))
                snapshot["artifact_sha256"][model] = {str(p.relative_to(root)): fingerprint(p) for p in sorted(artifacts) if p.is_file()}
            output = self.path / "evaluations" / f"eval_{stamp()}"
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / "selection.json", snapshot)
            write_json(output / "runs.json", manifest)
            write_json(output / "status.json", {"status": "running"})
            shutil.copyfile(suite_path, output / "suite.json")
            shutil.copyfile(suite_path.parent / "freeze.json", output / "freeze.json")
            print("Evaluating selected attempts:", json.dumps(selected, indent=2), flush=True)
        try:
            evaluate_runs(runs, output / "suite.json", output / "results", excluded,
                          snapshot["context"], device)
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

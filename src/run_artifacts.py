import json
import os
import tempfile
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def apply_json_defaults(parser, argv=None):
    """Load JSON defaults from ``--config`` onto ``parser`` before final parsing."""
    preliminary, _ = parser.parse_known_args(argv)
    if not getattr(preliminary, "config", None):
        return
    defaults = json.loads(Path(preliminary.config).read_text())
    allowed = {action.dest for action in parser._actions} - {"help", "config"}
    if set(defaults) - allowed:
        parser.error(f"Unknown configuration keys: {sorted(set(defaults) - allowed)}")
    parser.set_defaults(**defaults)


class RunArtifacts:
    def __init__(self, path):
        self.path = Path(path).resolve()

    @classmethod
    def create(cls, root, config, run_name=None):
        name = run_name or datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S_%f")
        if Path(name).name != name:
            raise ValueError("Run name must be a single directory name.")
        path = Path(root) / name
        path.mkdir(parents=True, exist_ok=False)
        run = cls(path)
        (path / "checkpoints").mkdir()
        run.write("run_config.json", {**config, "run_dir": str(path.resolve())})
        run.write("trainer_log.json", [])
        run.write("run_status.json", {"status": "initialized"})
        packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"]})
        (path / "requirements_freeze.txt").write_text("\n".join(packages) + "\n")
        return run

    def write(self, name, value):
        write_json(self.path / name, value)

    def log(self, record):
        path = self.path / "trainer_log.json"
        records = json.loads(path.read_text()) if path.exists() else []
        records.append(record)
        self.write("trainer_log.json", records)

    def status(self, state, **details):
        self.write("run_status.json", {"status": state, **details})

    def provenance(self, sample):
        manifest = {split: [{"sha256": d["sha256"], "source_label": d["source_label"]}
                            for d in sample["documents"] if d["split"] == split]
                    for split in ("train", "eval")}
        self.write("split_manifest.json", manifest)

"""Rank only comparable validation losses; never use frozen test scores."""
import json
import math
from pathlib import Path

from src.financial_eval import suite_digest


def validation_summary(path, model):
    path = Path(path)
    config = json.loads((path / "run_config.json").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    value = metrics.get("adapted", {}).get("eval_loss")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Missing or non-finite final validation loss.")
    if model == "scratch":
        protocol = metrics.get("validation_protocol")
        if not protocol or protocol.get("method") != "fixed_seed_hdf5_v1":
            raise ValueError("Legacy scratch validation is stochastic; retain without automatic ranking.")
        identity = {"sample": config["shared_sample_sha256"], "model": config["config"].get("arch"),
                    "tokenizer": config["config"].get("tokenizer"), "protocol": protocol}
    else:
        args = config["args"]
        stats = json.loads((path / "data_stats.json").read_text())
        identity = {"sample": config["shared_sample_sha256"], "model": config["MODEL_ID"],
                    "model_sha": config["model_sha"], "block_size": config["BLOCK_SIZE"],
                    "eval_seed": args["seed"], "eval_blocks": stats["eval_blocks_used"],
                    "dtype": config["compute_dtype"], "quantization": config["quantization"],
                    "device": config.get("device"),
                    "method": "packed_validation_blocks_v1"}
    return {"loss": float(value), "protocol": suite_digest(identity), "settings": identity}

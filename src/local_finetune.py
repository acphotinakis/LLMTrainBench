import argparse
import gc
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

from src.run_artifacts import RunArtifacts, write_json
from src.training_data import evaluation_exclusions, load_sample, token_blocks
from src.training_performance import PerformanceReport, synchronize


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Financial LoRA on Apple MPS, CUDA, or CPU.")
    parser.add_argument("--config", default=None, help="JSON defaults; explicit CLI flags override them.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--sample", default="data/shared/financial_sample_30k_v1.json")
    parser.add_argument("--evaluation-root", default="llm_flow_evaluation/suites")
    parser.add_argument("--allow-no-evaluation", action="store_true")
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--quantization", choices=["auto", "none", "nf4"], default="auto")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=1024)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-steps", type=int, default=None)
    budget.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--eval-blocks", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--perf-every", type=int, default=10, help="Report training throughput every N optimizer steps; 0 disables.")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--resume", default=None, help="Existing checkpoints/checkpoint-N directory.")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--inference-only", default=None)
    parser.add_argument("--prompt", default="The company's operating cash flow increased because")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        defaults = json.loads(Path(preliminary.config).read_text())
        allowed = {action.dest for action in parser._actions} - {"help", "config"}
        if set(defaults) - allowed:
            parser.error(f"Unknown configuration keys: {sorted(set(defaults) - allowed)}")
        parser.set_defaults(**defaults)
        explicit = argv if argv is not None else sys.argv[1:]
        if any(flag == "--max-steps" or flag.startswith("--max-steps=") for flag in explicit):
            parser.set_defaults(epochs=None)
        if any(flag == "--epochs" or flag.startswith("--epochs=") for flag in explicit):
            parser.set_defaults(max_steps=None)
    args = parser.parse_args(argv)
    if args.perf_every < 0:
        parser.error("perf-every must be nonnegative")
    if args.epochs is not None and args.max_steps is not None:
        parser.error("Choose epochs or max-steps, not both.")
    for name in ("batch_size", "grad_accum", "eval_blocks", "eval_every", "save_every", "lora_r", "lora_alpha"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.block_size < 2 or (args.max_steps is not None and args.max_steps < 1) or (args.epochs is not None and args.epochs <= 0):
        parser.error("Block size >=2 and positive training budget required.")
    return args


def device_settings(requested="auto", quantization="auto"):
    import torch

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple MPS is unavailable.")
    if quantization == "auto":
        quantization = "nf4" if requested == "cuda" else "none"
    if quantization == "nf4" and requested != "cuda":
        raise ValueError("NF4 bitsandbytes training requires CUDA; use --quantization none on MPS/CPU.")
    dtype = torch.float32
    if requested == "cuda":
        if torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.bfloat16
        elif quantization == "nf4":
            dtype = torch.float16
    return requested, quantization, dtype


def clear_device(device):
    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def resolve_model(model_id, revision):
    from huggingface_hub import HfApi

    path = Path(model_id)
    if path.is_dir():
        path = path.resolve()
        fingerprint = hashlib.sha256()
        for file in sorted(path.iterdir()):
            if file.is_file():
                fingerprint.update(file.name.encode())
                with file.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        fingerprint.update(chunk)
        return str(path), "local:" + fingerprint.hexdigest()
    return model_id, HfApi().model_info(model_id, revision=revision).sha


def load_base(model_id, revision, device, quantization, dtype):
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": dtype, "attn_implementation": "sdpa"}
    if not revision.startswith("local:"):
        kwargs["revision"] = revision
    if quantization == "nf4":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Install the CUDA extra with uv sync --extra cuda for NF4.") from error
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", "0"))}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if quantization == "none":
        model.to(device)
    return model


def run_inference(adapter_dir, prompt, device="auto", max_new_tokens=80):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    path = Path(adapter_dir)
    config = json.loads((path / "run_config.json").read_text())
    device, _, dtype = device_settings(device, "none")
    quantization = config.get("quantization", "none") if device == "cuda" else "none"
    base = load_base(config["MODEL_ID"], config["model_sha"], device, quantization, dtype)
    model = PeftModel.from_pretrained(base, str(path), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(result[0], skip_special_tokens=True)
    del model, base
    clear_device(device)
    return text


def train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainerState,
        TrainingArguments,
        set_seed,
    )

    device, quantization, dtype = device_settings(args.device, args.quantization)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1 and device != "cuda":
        raise ValueError("Distributed training is CUDA-only.")
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl")
    set_seed(args.seed)
    excluded = set() if args.allow_no_evaluation else evaluation_exclusions(args.evaluation_root)
    sample = load_sample(args.sample, excluded)
    model_id, model_sha = resolve_model(args.model_id, args.model_revision)
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if not (checkpoint / "trainer_state.json").is_file():
            raise ValueError("Resume requires a complete Trainer checkpoint directory.")
        run = RunArtifacts(checkpoint.parent.parent)
        config = json.loads((run.path / "run_config.json").read_text())
        if config["MODEL_ID"] != model_id or config["model_sha"] != model_sha or config["shared_sample_sha256"] != sample["sample_sha256"]:
            raise ValueError("Resume model/revision/sample differs from the original run.")
        for key, value in {"BLOCK_SIZE": args.block_size, "MICRO_BATCH": args.batch_size,
                           "GRAD_ACCUM": args.grad_accum, "world_size": world,
                           "quantization": quantization}.items():
            if config[key] != value:
                raise ValueError(f"Resume setting differs: {key}")
        for key in ("lora_r", "lora_alpha", "seed", "learning_rate"):
            if config["args"][key] != getattr(args, key):
                raise ValueError(f"Resume setting differs: {key}")
        if rank == 0:
            config.setdefault("resume_history", []).append({"checkpoint": str(checkpoint), "args": vars(args)})
            run.write("run_config.json", config)
    else:
        config = {"MODEL_ID": model_id, "model_sha": model_sha, "DATASET_ID": sample["source_id"],
                      "dataset_sha": sample["source_revision"], "MAX_DOC_CHARS": sample["settings"]["max_chars"],
                      "shared_sample_sha256": sample["sample_sha256"], "shared_sample_path": str(Path(args.sample).resolve()),
                      "BLOCK_SIZE": args.block_size, "MICRO_BATCH": args.batch_size, "GRAD_ACCUM": args.grad_accum,
                      "world_size": world, "backend": "peft", "device": device, "compute_dtype": str(dtype),
                      "quantization": quantization, "args": vars(args), "provenance": "document_hashes"}
        path_message = [None]
        if rank == 0:
            root = args.output_dir or f"runs/{Path(model_id).name.lower()}_financial_lora"
            run = RunArtifacts.create(root, config, args.run_name)
            run.provenance(sample)
            path_message[0] = str(run.path.resolve())
        if world > 1:
            torch.distributed.broadcast_object_list(path_message, src=0)
            run = RunArtifacts(path_message[0])
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **({} if model_sha.startswith("local:") else {"revision": model_sha}))
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer requires an EOS token.")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        splits, stats = {}, {}
        for split in ("train", "eval"):
            docs = [d for d in sample["documents"] if d["split"] == split]
            blocks, stats[split] = token_blocks(docs, lambda text: tokenizer(text, add_special_tokens=False)["input_ids"],
                                               tokenizer.eos_token_id, args.block_size)
            splits[split] = Dataset.from_dict({"input_ids": blocks})
        splits["eval"] = splits["eval"].shuffle(seed=args.seed).select(range(min(args.eval_blocks, len(splits["eval"]))))
        if rank == 0:
            run.write("data_stats.json", {"sampling": sample["sampling"], **stats,
                                           "eval_blocks_used": len(splits["eval"]), "text_field": "source"})
        model = load_base(model_id, model_sha, device, quantization, dtype)
        if args.block_size > model.config.max_position_embeddings:
            raise ValueError("Block size exceeds model capacity.")
        model.config.use_cache = False
        model.config.pad_token_id = tokenizer.pad_token_id
        if quantization == "nf4":
            model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = {
            "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "gpt_neox": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        }.get(model.config.model_type)
        if not targets or any(not any(n.endswith("." + target) for n, _ in model.named_modules()) for target in targets):
            raise ValueError("Unsupported architecture or missing LoRA projections.")
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                               lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                               target_modules=targets))
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        model.enable_input_require_grads()

        def collate(examples):
            ids = torch.tensor([row["input_ids"] for row in examples], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

        counts = {"training_input_tokens": 0, "supervised_targets": 0, "evaluation_input_tokens": 0}
        previous = dict(counts)
        if args.resume:
            previous = json.loads((Path(args.resume) / "token_counts.json").read_text())

        def totals():
            return {k: previous[k] + v * world for k, v in counts.items()}

        class CountingTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                training = model.training
                result = super().compute_loss(model, inputs, return_outputs=return_outputs,
                                              num_items_in_batch=num_items_in_batch)
                loss = result[0] if return_outputs else result
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite loss; check precision and data.")
                key = "training_input_tokens" if training else "evaluation_input_tokens"
                counts[key] += inputs["input_ids"].numel()
                if training:
                    counts["supervised_targets"] += inputs["input_ids"].shape[0] * (inputs["input_ids"].shape[1] - 1)
                return result

        performance = PerformanceReport(device, args.batch_size * args.grad_accum * world)
        from src.validation_checkpoints import ValidationTracker
        validation_protocol = {'method': 'fixed_packed_validation_v1',
                               'model_sha': model_sha,
                               'validation_blocks_sha256': hashlib.sha256(json.dumps(list(splits['eval']['input_ids'])).encode()).hexdigest(),
                               'sample_sha256': sample['sample_sha256'], 'seed': args.seed,
                               'blocks': len(splits['eval']), 'block_size': args.block_size,
                               'batch_size': args.batch_size, 'world_size': world,
                               'dtype': str(dtype), 'quantization': quantization}
        tracker = ValidationTracker(run.path, validation_protocol) if rank == 0 else None
        selection_active = False

        def save_best_adapter(folder, adapter_model=model):
            destination = folder / 'adapter'
            adapter_model.save_pretrained(str(destination))
            tokenizer.save_pretrained(str(destination))
            write_json(destination / 'run_config.json', json.loads((run.path / 'run_config.json').read_text()))
            return destination

        class ArtifactCallback(TrainerCallback):
            def on_evaluate(self, training_args, state, control, metrics=None, **kwargs):
                if selection_active and state.is_world_process_zero and metrics and 'eval_loss' in metrics:
                    tracker.consider(float(metrics['eval_loss']), state.global_step, save_best_adapter,
                                     {**totals(), 'optimizer_steps': state.global_step})

            def on_step_begin(self, training_args, state, control, **kwargs):
                if args.perf_every and state.is_world_process_zero:
                    synchronize(device)
                    performance.begin(time.perf_counter(), totals()["training_input_tokens"])

            def on_log(self, training_args, state, control, logs=None, **kwargs):
                if state.is_world_process_zero:
                    run.log({"step": state.global_step, "epoch": state.epoch, **(logs or {}), **totals()})

            def on_step_end(self, training_args, state, control, **kwargs):
                if state.is_world_process_zero:
                    if args.perf_every:
                        synchronize(device)
                        performance.end(time.perf_counter(), totals()["training_input_tokens"])
                        if state.global_step % args.perf_every == 0 or state.global_step == state.max_steps:
                            from tqdm.auto import tqdm

                            record = performance.record(state.global_step, state.max_steps, time.perf_counter())
                            tqdm.write(performance.format(record))
                            run.log(record)
                    run.write("token_counts.json", {**totals(), "optimizer_steps": state.global_step})

            def on_save(self, training_args, state, control, **kwargs):
                if state.is_world_process_zero:
                    write_json(run.path / "checkpoints" / f"checkpoint-{state.global_step}" / "token_counts.json",
                               {**totals(), 'optimizer_steps': state.global_step})

        required = {"eval_strategy", "use_cpu", "gradient_checkpointing_kwargs"}
        if not required <= set(inspect.signature(TrainingArguments).parameters):
            raise RuntimeError("Unsupported Transformers API; run uv sync to restore project dependencies.")
        training_args = TrainingArguments(
            output_dir=str(run.path / "checkpoints"), max_steps=args.max_steps or -1,
            num_train_epochs=args.epochs or 1,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, learning_rate=args.learning_rate,
            lr_scheduler_type="cosine", warmup_steps=0.05, optim="adamw_torch",
            bf16=device == "cuda" and dtype == torch.bfloat16,
            fp16=device == "cuda" and dtype == torch.float16, use_cpu=device == "cpu",
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_pin_memory=device == "cuda", prediction_loss_only=True,
            eval_strategy="no" if args.skip_eval else "steps", eval_steps=args.eval_every,
            save_strategy="steps", save_steps=args.save_every, save_total_limit=2,
            logging_steps=1, logging_first_step=True, report_to="none", seed=args.seed,
            data_seed=args.seed, remove_unused_columns=False, ddp_find_unused_parameters=False,
        )
        trainer = CountingTrainer(model=model, args=training_args, train_dataset=splits["train"],
                                  eval_dataset=splits["eval"], data_collator=collate,
                                  processing_class=tokenizer, callbacks=[ArtifactCallback()])
        if trainer.args.device.type != device:
            raise RuntimeError(f"Trainer selected {trainer.args.device}, requested {device}.")
        baseline_path = run.path / "baseline_metrics.json"
        if args.resume:
            baseline = json.loads(baseline_path.read_text())
        elif args.skip_eval:
            baseline = {"skipped": True}
        else:
            with model.disable_adapter():
                baseline = trainer.evaluate(metric_key_prefix="baseline")
                baseline["baseline_perplexity"] = float(torch.exp(torch.tensor(baseline["baseline_loss"], dtype=torch.float64)))
        if rank == 0:
            run.write("baseline_metrics.json", baseline)
            run.status("training")
        start = time.perf_counter()
        selection_active = True
        resumed_state = TrainerState.load_from_json(str(Path(args.resume) / "trainer_state.json")) if args.resume else None
        budget_done = resumed_state is not None and (
            (args.max_steps is not None and resumed_state.global_step >= args.max_steps)
            or (args.max_steps is None and (resumed_state.epoch or 0) >= (args.epochs or 1))
        )
        if budget_done:
            model.load_adapter(str(args.resume), adapter_name="default", is_trainable=True, torch_device=str(trainer.args.device))
            trainer.state = resumed_state
            trainer.state.is_world_process_zero = rank == 0
            trainer.state.is_local_process_zero = int(os.environ.get("LOCAL_RANK", "0")) == 0
            training_metrics = {"resume_finalization_only": True, "train_runtime": 0.0}
            if rank == 0:
                print("[resume] Training budget already reached; finalizing saved weights and evaluation without another update.")
        else:
            training_metrics = trainer.train(resume_from_checkpoint=args.resume).metrics
        seconds = time.perf_counter() - start
        trainer.save_model(str(run.path / "adapter"))
        if rank == 0:
            tokenizer.save_pretrained(str(run.path / "adapter"))
            run.write("adapter/run_config.json", json.loads((run.path / "run_config.json").read_text()))
            run.status("weights_saved")
        adapted = {"skipped": True} if args.skip_eval else trainer.evaluate()
        if not args.skip_eval:
            adapted["eval_perplexity"] = float(torch.exp(torch.tensor(adapted["eval_loss"], dtype=torch.float64)))
        if rank == 0:
            tracker.finish(run.path / 'adapter', trainer.state.global_step,
                           adapted.get('eval_loss'), {**totals(), 'optimizer_steps': trainer.state.global_step})
            run.write("metrics.json", {"baseline": baseline, "adapted": adapted,
                                        "loss_change": None if args.skip_eval else adapted["eval_loss"] - baseline["baseline_loss"],
                                        "training": {**training_metrics, **totals(), "optimizer_steps": trainer.state.global_step,
                                                     "epoch": trainer.state.epoch, "wall_seconds": seconds}})
            run.write("token_counts.json", {**totals(), "optimizer_steps": trainer.state.global_step})
            trainer.save_state()
            run.status("complete")
            print("Saved run:", run.path)
        del trainer, model
        clear_device(device)
        return run.path
    except BaseException as error:
        if rank == 0:
            run.status("failed", error=str(error))
        raise
    finally:
        if world > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv=None, default_config=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if default_config is not None and not any(
        flag == "--config" or flag.startswith("--config=") for flag in argv
    ):
        argv = ["--config", str(default_config), *argv]
    args = parse_args(argv)
    if "LOCAL_RANK" not in os.environ and args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    if args.inference_only:
        print(run_inference(args.inference_only, args.prompt, args.device, args.max_new_tokens))
    else:
        train(args)

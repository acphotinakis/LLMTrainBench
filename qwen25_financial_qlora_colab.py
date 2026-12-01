#!/usr/bin/env python3
"""
Qwen2.5-1.5B Financial Continued Pretraining with QLoRA (Local & Distributed)

Converted from `qwen25_financial_qlora_colab.ipynb`.
Supports both:
  1. Single GPU: `python3 qwen25_financial_qlora_local.py --gpu-id 0`
  2. Multi-GPU DDP (e.g., 10x Tesla P4s):
     `torchrun --nproc_per_node=10 qwen25_financial_qlora_local.py`
     or
     `accelerate launch --num_processes=10 qwen25_financial_qlora_local.py`
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import unicodedata

# Environment variables for deterministic execution and disabling telemetry
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import warnings
warnings.filterwarnings("ignore", message=".*Sliding Window Attention is enabled.*")



def save_json(path, obj):
    """Save an object as formatted JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def select_text_field(rows, requested):
    columns = set(rows[0])
    if requested is not None:
        if requested not in columns:
            raise ValueError(f"TEXT_FIELD={requested!r} is absent. Columns: {sorted(columns)}")
        if not any(isinstance(r.get(requested), str) and r[requested].strip() for r in rows):
            raise TypeError(f"{requested!r} has no nonempty string in preview. Inspect schema before training.")
        return requested
    choices = [k for k in ("source", "text", "content", "document")
               if k in columns and any(isinstance(r.get(k), str) and r[k].strip() for r in rows)]
    if len(choices) != 1:
        raise ValueError(f"Ambiguous/missing text field: {choices}. Set TEXT_FIELD explicitly.")
    return choices[0]


def clean_text(value, min_chars=80, max_chars=32768):
    if not isinstance(value, str):
        return None, False
    value = unicodedata.normalize("NFKC", value).replace("\x00", "").strip()
    capped = len(value) > max_chars
    value = value[:max_chars].strip()
    if len(value) < min_chars:
        return None, capped
    return value, capped


def text_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def pack_documents(documents, tok, block_size, dataset_cls):
    blocks, pending = [], []
    tokens = 0
    for doc in documents:
        ids = tok(doc["text"], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        ids = ids + [tok.eos_token_id]
        tokens += len(ids)
        pending.extend(ids)
        offset = 0
        while len(pending) - offset >= block_size:
            blocks.append(pending[offset:offset + block_size])
            offset += block_size
        pending = pending[offset:]
    if not blocks:
        raise ValueError("Not enough tokens for one block. Increase sample or lower BLOCK_SIZE.")
    return dataset_cls.from_dict({"input_ids": blocks}), {
        "tokens": tokens,
        "blocks": len(blocks),
        "tail_tokens_dropped": len(pending),
    }


def add_perplexity(metrics, prefix):
    result = dict(metrics)
    loss = float(result[f"{prefix}_loss"])
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite {prefix} loss. Inspect data, GPU precision, and learning rate.")
    result[f"{prefix}_perplexity"] = math.exp(loss) if loss < 700 else None
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen2.5 financial QLoRA continued pretraining (Local & Distributed Runner)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B", help="Base model HuggingFace ID")
    parser.add_argument("--dataset-id", type=str, default="alwaysgood/financial-english-source-corpus", help="Dataset HuggingFace ID")
    parser.add_argument("--model-revision", type=str, default="main", help="Model git revision/commit")
    parser.add_argument("--dataset-revision", type=str, default="main", help="Dataset git revision/commit")
    parser.add_argument("--dataset-config", type=str, default=None, help="Dataset configuration name")
    parser.add_argument("--dataset-split", type=str, default="train", help="Dataset split")
    parser.add_argument("--text-field", type=str, default="source", help="Text column name")
    parser.add_argument("--output-dir", type=str, default="./outputs/qwen_financial_qlora", help="Output directory")
    parser.add_argument("--run-name", type=str, default=None, help="Specific subfolder name for run output")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample-docs", type=int, default=3000, help="Number of documents to sample")
    parser.add_argument("--max-scanned-rows", type=int, default=30000, help="Max rows to stream from dataset")
    parser.add_argument("--shuffle-buffer", type=int, default=1000, help="Stream shuffle buffer size")
    parser.add_argument("--block-size", type=int, default=1024, help="Sequence block length")
    parser.add_argument("--eval-fraction", type=float, default=0.05, help="Validation split fraction")
    parser.add_argument("--eval-blocks", type=int, default=64, help="Max blocks to evaluate")
    parser.add_argument("--max-steps", type=int, default=100, help="Total training steps")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (per device)")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--eval-every", type=int, default=50, help="Evaluation frequency in steps")
    parser.add_argument("--save-every", type=int, default=50, help="Checkpoint frequency in steps")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA GPU ID for single-GPU execution")
    parser.add_argument("--skip-eval", action="store_true", help="Skip baseline and final evaluation")
    parser.add_argument("--inference-only", type=str, default=None, help="Path to adapter directory to test inference only without training")
    parser.add_argument("--prompt", type=str, default="The company's operating cash flow increased during the quarter, primarily because", help="Prompt for post-training generation test")
    return parser.parse_args()


def check_and_import_dependencies():
    """Verify and import ML libraries with clear error messages if packages are missing."""
    missing = []
    for pkg in ["torch", "transformers", "peft", "trl", "datasets", "bitsandbytes", "accelerate", "huggingface_hub"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        sys.stderr.write(
            f"\n[ERROR] Missing required packages: {', '.join(missing)}\n"
            f"Please install them using:\n"
            f"    pip install -r requirements-qlora.txt\n\n"
        )
        sys.exit(1)


def run_training(args):
    check_and_import_dependencies()

    import torch
    import torch.distributed as dist
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi, login
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU with CUDA is required for bitsandbytes 4-bit QLoRA.")

    # Detect distributed training environment (torchrun / accelerate launch)
    local_rank_env = os.environ.get("LOCAL_RANK", None)
    is_distributed = local_rank_env is not None and int(local_rank_env) != -1

    if is_distributed:
        local_rank = int(local_rank_env)
        global_rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        torch.cuda.set_device(local_rank)
        current_device_id = local_rank
    else:
        local_rank = 0
        global_rank = 0
        world_size = 1
        current_device_id = args.gpu_id
        torch.cuda.set_device(current_device_id)

    is_main_process = (global_rank == 0)

    device_map = {"": current_device_id}
    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    set_seed(args.seed + global_rank)

    if is_main_process:
        versions = {
            p: version(p)
            for p in ["torch", "transformers", "trl", "peft", "datasets", "accelerate", "bitsandbytes", "huggingface_hub"]
        }
        print(f"Distributed mode: {is_distributed} (World size: {world_size})")
        print("GPU detected:", torch.cuda.get_device_name(current_device_id), f"(ID: {current_device_id})")
        print(f"Per-GPU VRAM: {round(torch.cuda.get_device_properties(current_device_id).total_memory / 2**30, 1)} GiB | Compute dtype: {compute_dtype}")
        effective_batch = world_size * args.grad_accum
        print(f"Global effective batch size: {effective_batch} sequences/step | {effective_batch * args.block_size} tokens/step")

    # Hugging Face authentication
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and is_main_process:
        login(token=hf_token, add_to_git_credential=False)
        print("Logged in to Hugging Face Hub using HF_TOKEN.")

    # Synchronize run_name across all ranks
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = os.environ.get("EXPERIMENT_RUN_NAME")
        if not run_name:
            run_name = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
            os.environ["EXPERIMENT_RUN_NAME"] = run_name

    run_dir = Path(args.output_dir) / run_name
    checkpoint_dir = run_dir / "checkpoints"
    adapter_dir = run_dir / "adapter"

    api = HfApi()
    model_sha = api.model_info(args.model_id, revision=args.model_revision).sha
    dataset_sha = api.dataset_info(args.dataset_id, revision=args.dataset_revision).sha

    if is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Run output directory: {run_dir}")
        print(f"Model SHA: {model_sha} | Dataset SHA: {dataset_sha}")
        config_record = {
            "args": vars(args),
            "is_distributed": is_distributed,
            "world_size": world_size,
            "model_sha": model_sha,
            "dataset_sha": dataset_sha,
            "compute_dtype": str(compute_dtype),
            "run_dir": str(run_dir),
            "adapter_dir": str(adapter_dir),
        }
        save_json(run_dir / "run_config.json", config_record)

    # 1. Dataset streaming & preprocessing
    if is_main_process:
        print(f"Streaming dataset: {args.dataset_id}...")
    stream = load_dataset(
        args.dataset_id,
        name=args.dataset_config,
        split=args.dataset_split,
        revision=dataset_sha,
        streaming=True,
    )

    preview = list(itertools.islice(iter(stream), 5))
    if not preview:
        raise ValueError("The selected dataset split is empty.")

    selected_field = select_text_field(preview, args.text_field)
    docs, seen = [], set()
    sample_stats = Counter()
    shuffled = stream.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    for row in itertools.islice(shuffled, args.max_scanned_rows):
        sample_stats["scanned"] += 1
        if selected_field not in row:
            raise ValueError("Selected text field missing in streamed row.")
        text, capped = clean_text(row[selected_field])
        sample_stats["character_capped"] += int(capped)
        if text is None:
            sample_stats["invalid_or_short"] += 1
            continue
        digest = text_hash(text)
        if digest in seen:
            sample_stats["duplicates"] += 1
            continue
        seen.add(digest)
        docs.append({"text": text, "sha256": digest, "source_label": str(row.get("dataset", "unknown"))})
        if len(docs) == args.sample_docs:
            break

    if len(docs) < 100:
        raise ValueError(f"Only {len(docs)} usable documents. Increase MAX_SCANNED_ROWS.")

    ordered_docs = list(docs)
    random.Random(args.seed).shuffle(ordered_docs)
    n_eval = max(16, round(len(ordered_docs) * args.eval_fraction))
    eval_docs, train_docs = ordered_docs[:n_eval], ordered_docs[n_eval:]
    assert set(d["sha256"] for d in train_docs).isdisjoint(d["sha256"] for d in eval_docs)

    if is_main_process:
        split_manifest = {
            "train": [{k: d[k] for k in ("sha256", "source_label")} for d in train_docs],
            "eval": [{k: d[k] for k in ("sha256", "source_label")} for d in eval_docs],
        }
        save_json(run_dir / "split_manifest.json", split_manifest)
        print(f"Sampled {len(docs)} documents: {len(train_docs)} train / {len(eval_docs)} eval")

    # 2. Tokenization & Packing
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=model_sha, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("A valid EOS token is required for document boundaries.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_data, train_token_stats = pack_documents(train_docs, tokenizer, args.block_size, Dataset)
    eval_data, eval_token_stats = pack_documents(eval_docs, tokenizer, args.block_size, Dataset)
    eval_data = eval_data.shuffle(seed=args.seed).select(range(min(args.eval_blocks, len(eval_data))))

    if is_main_process:
        data_stats = {
            "sampling": dict(sample_stats),
            "train": train_token_stats,
            "eval": eval_token_stats,
            "eval_blocks_used": len(eval_data),
            "text_field": selected_field,
        }
        save_json(run_dir / "data_stats.json", data_stats)

    del docs, ordered_docs, train_docs, eval_docs, preview, stream, shuffled, seen
    gc.collect()

    # 3. Model Loading (4-bit NF4) & LoRA Adapter Setup
    if is_main_process:
        print("Loading base model in 4-bit...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=model_sha,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    missing = [name for name in targets if not any(n.endswith("." + name) for n, _ in model.named_modules())]
    if missing:
        raise ValueError(f"Qwen projection modules missing: {missing}")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_config)
    if is_main_process:
        model.print_trainable_parameters()

    # 4. Trainer Configuration
    class CausalLMCollator:
        def __init__(self, tok):
            self.tok = tok

        def __call__(self, examples):
            batch = self.tok.pad(
                [{"input_ids": x["input_ids"], "attention_mask": [1] * len(x["input_ids"])} for x in examples],
                padding=True,
                return_tensors="pt",
            )
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
            return batch

    collator = CausalLMCollator(tokenizer)
    cfg_fields = inspect.signature(SFTConfig).parameters
    trainer_fields = inspect.signature(SFTTrainer.__init__).parameters

    cfg_kwargs = dict(
        output_dir=str(checkpoint_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=5,
        logging_first_step=True,
        eval_steps=args.eval_every,
        save_strategy="steps",
        save_steps=args.save_every,
        save_total_limit=2,
        load_best_model_at_end=False,
        prediction_loss_only=True,
        report_to="none",
        push_to_hub=False,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],
        packing=False,
        ddp_find_unused_parameters=False,
    )
    strategy_key = "eval_strategy" if "eval_strategy" in cfg_fields else "evaluation_strategy"
    cfg_kwargs[strategy_key] = "steps"
    length_key = "max_length" if "max_length" in cfg_fields else "max_seq_length"
    if length_key in cfg_fields:
        cfg_kwargs[length_key] = args.block_size
    if "dataset_kwargs" in cfg_fields:
        cfg_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    for name in ("completion_only_loss", "assistant_only_loss", "padding_free"):
        if name in cfg_fields:
            cfg_kwargs[name] = False

    training_args = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in cfg_fields})
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collator,
    )
    if "processing_class" in trainer_fields:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_fields:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    del trainer_kwargs
    if is_main_process:
        print("Trainer initialized successfully.")

    # 5. Baseline Evaluation & Training
    baseline_metrics = {}
    if not args.skip_eval:
        if is_main_process:
            print("Evaluating base model before fine-tuning...")
        with model.disable_adapter():
            baseline_metrics = add_perplexity(trainer.evaluate(metric_key_prefix="baseline"), "baseline")
        if is_main_process:
            save_json(run_dir / "baseline_metrics.json", baseline_metrics)
            print("Base metrics:", baseline_metrics)

    if is_main_process:
        print(f"Starting QLoRA training for {args.max_steps} steps...")
    train_result = trainer.train()

    final_metrics = {}
    if not args.skip_eval:
        if is_main_process:
            print("Evaluating adapted model...")
        final_metrics = add_perplexity(trainer.evaluate(metric_key_prefix="eval"), "eval")
        if is_main_process:
            comparison = {
                "baseline": baseline_metrics,
                "adapted": final_metrics,
                "loss_change": final_metrics["eval_loss"] - baseline_metrics.get("baseline_loss", float("nan")),
                "training": train_result.metrics,
            }
            save_json(run_dir / "metrics.json", comparison)
            print("Final comparison:\n", json.dumps(comparison, indent=2))

    # 6. Save Adapter & Run Artifacts (Main Process Only)
    if is_main_process:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        trainer.save_state()
        save_json(run_dir / "trainer_log.json", trainer.state.log_history)
        save_json(adapter_dir / "run_config.json", config_record)

        try:
            freeze_output = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
            (run_dir / "requirements_freeze.txt").write_text(freeze_output)
        except Exception as e:
            print(f"Warning: could not freeze pip requirements: {e}")

        print(f"Final adapter successfully saved to: {adapter_dir}")
        print(f"Saved artifacts in run directory: {sorted(p.name for p in run_dir.iterdir())}")

    if is_distributed and dist.is_initialized():
        dist.barrier()

    # 7. Quick Inference Validation (Main Process Only)
    if is_main_process:
        print("\n--- Running Quick Post-Training Inference Validation ---")
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

        run_inference(adapter_dir=adapter_dir, prompt=args.prompt, gpu_id=current_device_id)


def run_inference(adapter_dir, prompt, gpu_id=0):
    """Loads a saved adapter and generates text for a given prompt."""
    check_and_import_dependencies()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_path = Path(adapter_dir)
    config_file = adapter_path / "run_config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found at {config_file}")

    saved_config = json.loads(config_file.read_text())
    base_model_id = saved_config["args"]["model_id"]
    model_sha = saved_config["model_sha"]

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    print(f"Loading adapter tokenizer from {adapter_path}...")
    inference_tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    if inference_tokenizer.pad_token_id is None:
        inference_tokenizer.pad_token = inference_tokenizer.eos_token
    inference_tokenizer.padding_side = "left"

    inference_quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"Loading base model {base_model_id} (revision: {model_sha})...")
    inference_base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        revision=model_sha,
        quantization_config=inference_quant,
        torch_dtype=compute_dtype,
        device_map={"": gpu_id},
        attn_implementation="sdpa",
    )
    inference_model = PeftModel.from_pretrained(inference_base, str(adapter_path), is_trainable=False)
    inference_model.eval()
    inference_model.config.use_cache = True

    device_str = f"cuda:{gpu_id}"
    inputs = inference_tokenizer(prompt, return_tensors="pt").to(device_str)
    with torch.inference_mode():
        generated = inference_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            repetition_penalty=1.05,
            eos_token_id=inference_tokenizer.eos_token_id,
            pad_token_id=inference_tokenizer.pad_token_id,
            use_cache=True,
        )

    output_text = inference_tokenizer.decode(generated[0], skip_special_tokens=True)
    print("\n[Prompt]:\n", prompt)
    print("\n[Generated Completion]:\n", output_text)
    return output_text


if __name__ == "__main__":
    args = parse_args()
    if args.inference_only:
        run_inference(adapter_dir=args.inference_only, prompt=args.prompt, gpu_id=args.gpu_id)
    else:
        run_training(args)

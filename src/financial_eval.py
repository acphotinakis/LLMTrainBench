import csv
import hashlib
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

MONEY = re.compile(r"\$\s*\d[\d,]*(?:\.\d+)?(?:\s+(?:thousand|million|billion|trillion))?", re.IGNORECASE)


def normalize_text(text):
    return unicodedata.normalize("NFKC", text).replace("\x00", "").strip()


def normalized_hash(text):
    return hashlib.sha256(" ".join(normalize_text(text).split()).encode("utf-8")).hexdigest()


def suite_digest(suite):
    payload = json.dumps(suite, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_answer(value):
    value = " ".join(value.strip().strip('"').casefold().split())
    match = re.fullmatch(
        r"(\$)?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion)?\s*(%)?",
        value,
    )
    if match:
        currency, number, scale, percent = match.groups()
        multiplier = {None: 1, "thousand": 10**3, "million": 10**6,
                      "billion": 10**9, "trillion": 10**12}[scale]
        number = Decimal(number.replace(",", "")) * multiplier
        return (currency or "") + format(number.normalize(), "f") + (percent or "")
    return value


def score_answer(response, answers):
    return float(canonical_answer(response) in {canonical_answer(a) for a in answers})


def load_runs(run_dirs, checkpoint='final'):
    runs, excluded = [], set()
    for label, directory in run_dirs.items():
        root = Path(directory)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
            raise ValueError("Run labels must contain only letters, digits, underscores, and hyphens.")
        config_path = root / "run_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
            if config.get("kind") == "scratch":
                if config.get("provenance") != "document_hashes":
                    raise ValueError("Scratch run lacks audited document provenance.")
                manifest = json.loads((root / "split_manifest.json").read_text())
                for split in ("train", "eval"):
                    if not manifest.get(split):
                        raise ValueError("Scratch split manifest is incomplete.")
                    for row in manifest[split]:
                        excluded.add(row["sha256"])
                for filename in ("initial_model.pt", "model.pt", "config.json", "tokenizer_spec.json"):
                    if not (root / "model" / filename).is_file():
                        raise ValueError(f"Scratch model artifact missing: {filename}")
                runs.append({"label": label, "kind": "scratch", "run_dir": str(root.resolve()),
                                 "model_id": "scratch/" + config["config"]["arch"], "model_sha": None,
                                 "dataset_id": config["DATASET_ID"], "dataset_sha": config["dataset_sha"],
                                 "training_config": {**config, 'run_dir': str(root.resolve())}})
                continue
        adapter = root / "adapter"
        required = [root / "run_config.json", root / "split_manifest.json",
                    adapter / "adapter_config.json", adapter / "adapter_model.safetensors",
                    adapter / "tokenizer_config.json"]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise ValueError(f"Incomplete run {label}: {missing}")
        config = json.loads(required[0].read_text())
        local_model = config.get("model_sha", "").startswith("local:")
        if local_model:
            from src.local_finetune import resolve_model
            if not Path(config.get("MODEL_ID", "")).is_dir() or resolve_model(config["MODEL_ID"], "main")[1] != config["model_sha"]:
                raise ValueError("Local base snapshot is missing or has changed.")
        elif not re.fullmatch(r"[0-9a-f]{40}", config.get("model_sha", "")):
            raise ValueError(f"Missing immutable model revision: {label}")
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        if adapter_config.get("base_model_name_or_path") != config["MODEL_ID"]:
            raise ValueError(f"Adapter/base model mismatch: {label}")
        if config.get("MAX_DOC_CHARS") != 32768:
            raise ValueError("Overlap checking currently requires MAX_DOC_CHARS=32768 in every run.")
        manifest = json.loads(required[1].read_text())
        if set(manifest) != {"train", "eval"} or not manifest["train"]:
            raise ValueError(f"Invalid split manifest: {label}")
        for split in manifest.values():
            for row in split:
                digest = row.get("sha256", "")
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"Invalid document hash: {label}")
                excluded.add(digest)
        runs.append({"label": label, "model_id": config["MODEL_ID"],
                         "model_sha": config["model_sha"], "dataset_id": config["DATASET_ID"],
                         "dataset_sha": config["dataset_sha"], "adapter": str(adapter),
                         "training_config": {**config, 'run_dir': str(root.resolve())},
                         "manifest_sha256": hashlib.sha256(required[1].read_bytes()).hexdigest(),
                         "adapter_sha256": hashlib.sha256(
                             (adapter / "adapter_model.safetensors").read_bytes()).hexdigest()})
    if not runs:
        raise ValueError("At least one completed run is required.")
    if len({(r["dataset_id"], r["dataset_sha"]) for r in runs}) != 1:
        raise ValueError("Training runs use different dataset revisions; align their source data first.")
    from src.validation_checkpoints import select_checkpoint
    for run in runs:
        select_checkpoint(run, checkpoint)
    return runs, excluded


def _split_quota(count, labels):
    """Split ``count`` evenly over sorted ``labels``; the first ``count % n`` labels get one extra."""
    base, extra = divmod(count, len(labels))
    return {label: base + (index < extra) for index, label in enumerate(labels)}


def build_suite(rows, excluded, dataset_sha, document_count=200, question_count=20, sources=None):
    """Freeze held-out passages and literal amount questions from ``rows``.

    With ``sources`` (raw ``dataset`` labels such as ``10k``), only rows from those sources are
    used and documents/questions are split evenly across them, so one shard cannot fill the suite.
    Without it the original first-come behavior, and so every existing suite digest, is unchanged.
    """
    if not 1 <= question_count <= document_count:
        raise ValueError("Require 1 <= question_count <= document_count.")
    quotas = None
    if sources is not None:
        labels = sorted({str(source) for source in sources})
        if not labels:
            raise ValueError("sources must name at least one source label.")
        if document_count < len(labels):
            raise ValueError("Need at least one document per requested source.")
        quotas = (_split_quota(document_count, labels), _split_quota(question_count, labels))
    documents, questions, seen = [], [], set()
    doc_counts, question_counts = Counter(), Counter()
    for row in rows:
        if not isinstance(row.get("source"), str):
            continue
        label = str(row.get("dataset", "unknown"))
        if quotas is not None and label not in quotas[0]:
            continue
        full = normalize_text(row["source"])
        capped = full[:32768].strip()
        digest = normalized_hash(capped)
        if digest in excluded or digest in seen or len(capped) < 80:
            continue
        seen.add(digest)
        passage = capped[:1200].strip()
        match = MONEY.search(passage)
        if quotas is None:
            docs_left = document_count - len(documents)
            questions_left = question_count - len(questions)
        else:
            docs_left = quotas[0][label] - doc_counts[label]
            questions_left = quotas[1][label] - question_counts[label]
        if docs_left <= 0 or (not match and docs_left <= questions_left):
            continue
        document_id = f"financial_{len(documents):04d}"
        documents.append({"id": document_id, "text": passage, "document_sha256": digest,
                          "capped_document": capped, "passage_sha256": normalized_hash(passage),
                          "source_label": label,
                          "source_file": str(row.get("source_file", "")), "source_index": str(row.get("index", ""))})
        doc_counts[label] += 1
        if match and questions_left > 0:
            questions.append({
                "id": f"amount_{len(questions):04d}", "document_id": document_id,
                "context": passage,
                "question": "What is the first dollar-denominated amount in the passage? Copy the amount including $ and any scale word. Return only the amount.",
                "answers": [match.group(0)], "category": "literal_amount_extraction",
            })
            question_counts[label] += 1
        if len(documents) == document_count and len(questions) == question_count:
            break
    if len(documents) != document_count or len(questions) != question_count:
        detail = ""
        if quotas is not None:
            detail = " Per source (documents, questions) found: " + json.dumps(
                {label: [doc_counts[label], question_counts[label]] for label in quotas[0]})
        raise ValueError("Insufficient unseen passages with dollar amounts. Increase scan budget or choose a new suite." + detail)
    suite = {"schema_version": 1, "dataset_sha": dataset_sha, "documents": documents,
                 "questions": questions, "purpose": "pilot", "reference_policy": "literal_first_dollar_amount"}
    if quotas is not None:
        suite["sources"] = sorted(quotas[0])
    audit_suite(suite, excluded)
    return suite


def audit_suite(suite, excluded):
    if suite.get("schema_version") != 1 or not suite.get("documents") or not suite.get("questions"):
        raise ValueError("Invalid or empty evaluation suite.")
    ids, hashes = set(), set()
    documents = {}
    for doc in suite["documents"]:
        if doc["id"] in ids or doc["document_sha256"] in hashes:
            raise ValueError("Duplicate evaluation document.")
        ids.add(doc["id"])
        hashes.add(doc["document_sha256"])
        if normalized_hash(doc["capped_document"]) != doc["document_sha256"]:
            raise ValueError("Document content/hash mismatch.")
        if doc["document_sha256"] in excluded:
            raise ValueError("Test document overlaps a recorded training/validation document.")
        if not doc["text"] or doc["text"] not in doc["capped_document"]:
            raise ValueError("Passage is not grounded in its source document.")
        if normalized_hash(doc["text"]) != doc["passage_sha256"]:
            raise ValueError("Passage content/hash mismatch.")
        if suite.get("sources") is not None and doc.get("source_label") not in suite["sources"]:
            raise ValueError("Document source is outside the suite's declared sources.")
        documents[doc["id"]] = doc
    question_ids = set()
    for question in suite["questions"]:
        doc = documents.get(question["document_id"])
        if question["id"] in question_ids or doc is None or question["context"] != doc["text"]:
            raise ValueError("Invalid question ID, source, or context.")
        question_ids.add(question["id"])
        if not question["answers"] or not all(isinstance(a, str) and a.strip() for a in question["answers"]):
            raise ValueError("Reference answers are required.")
        if question.get("category") == "literal_amount_extraction":
            match = MONEY.search(question["context"])
            if not match or question["answers"] != [match.group(0)]:
                raise ValueError("Extraction reference does not match the passage.")
        elif not question.get("reviewed", False):
            raise ValueError("Custom calculation/comprehension questions require reviewed=true.")


def qa_prompt(doc):
    return f"Passage:\n{doc['context']}\n\nQuestion: {doc['question']}\nAnswer:"


def qa_results(doc, results):
    from src.qa_protocol import answer_metrics

    strict = score_answer(results[0], doc["answers"])
    extra = answer_metrics(results[0], doc["answers"], strict)
    return {"acc": strict, **{k: v for k, v in extra.items() if k != "error_category"}}


def rolling_results(doc, results):
    return {"bits_per_byte": (float(results[0]), len(doc["text"].encode("utf-8")))}


def aggregate_bpb(items):
    return -sum(ll for ll, _ in items) / (sum(count for _, count in items) * math.log(2))


def make_tasks(suite_path):
    from lm_eval.api.task import ConfigurableTask

    suite = json.loads(Path(suite_path).read_text())
    stem = Path(suite_path).parent
    text_file, qa_file = stem / "financial_text.jsonl", stem / "financial_qa.jsonl"
    for path, records in [(text_file, suite["documents"]), (qa_file, suite["questions"])]:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    common = {"dataset_path": "json", "test_split": "test", "num_fewshot": 0}
    text = ConfigurableTask(config=dict(
        **common, task="financial_prose", dataset_kwargs={"data_files": {"test": str(text_file)}},
        output_type="loglikelihood_rolling", doc_to_text="", doc_to_target="{{text}}",
        process_results=rolling_results,
        metric_list=[{"metric": "bits_per_byte", "aggregation": aggregate_bpb, "higher_is_better": False}],
    ))
    qa = ConfigurableTask(config=dict(
        **common, task="financial_qa", dataset_kwargs={"data_files": {"test": str(qa_file)}},
        output_type="generate_until", doc_to_text=qa_prompt, doc_to_target=lambda d: d["answers"][0],
        process_results=qa_results,
        generation_kwargs={"do_sample": False, "max_gen_toks": 48, "until": ["\n"]},
        metric_list=[{"metric": key, "aggregation": "mean", "higher_is_better": True}
                     for key in ("acc", "normalized_amount_accuracy", "format_compliance")],
    ))
    return [text, qa]


EVAL_DTYPES = ("auto", "float32", "bfloat16")


def resolve_eval_dtype(requested, automatic):
    """``auto`` keeps device_settings' choice (BF16 on BF16-capable CUDA, else FP32)."""
    if requested in (None, "auto"):
        return automatic
    if requested not in EVAL_DTYPES:
        raise ValueError(f"Evaluation dtype must be one of {EVAL_DTYPES}.")
    import torch
    return getattr(torch, requested)


def evaluate_runs(runs, suite_path, output_dir, excluded, max_length=1024, device="cuda", dtype="auto"):
    from importlib.metadata import distributions

    import torch
    from lm_eval import simple_evaluate
    from peft import PeftModel
    from transformers import AutoTokenizer

    from src.financial_harness import FinancialHFLM
    from src.local_finetune import clear_device, device_settings, load_base
    from src.qa_protocol import (
        GENERATION,
        PROTOCOL_ID,
        answer_metrics,
        paired_summary,
        qa_summary,
    )

    device, _, automatic_dtype = device_settings(device, "none")
    dtype = resolve_eval_dtype(dtype, automatic_dtype)
    if device == "cuda" and dtype == torch.float32:
        # Keep FP32 matmuls in true FP32 on Ampere/Hopper so results match FP32-only GPUs (e.g. Tesla P4).
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    suite = json.loads(Path(suite_path).read_text())
    audit_suite(suite, excluded)
    digest = suite_digest(suite)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name('qa_protocol.py'),
               Path(__file__).with_name('financial_harness.py'), Path(__file__).with_name('scratch_harness.py'),
               Path(__file__).with_name('training_evidence.py'), Path(__file__).with_name('validation_checkpoints.py')]
    from src.training_evidence import training_summary
    evidence = training_summary(runs)
    (output / 'training_summary.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    for warning in evidence['warnings']:
        print('[evidence]', warning, flush=True)
    freeze = {"suite_sha256": digest, "dataset_sha": suite["dataset_sha"],
                  "protocol_id": PROTOCOL_ID, "generation": GENERATION,
                  'shared_suite_audit': json.loads((Path(suite_path).parent / 'shared_suite_audit.json').read_text())
                  if (Path(suite_path).parent / 'shared_suite_audit.json').is_file() else None,
                  "evaluator_sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  "uncertainty": {"accuracy": "Wilson 95%", "paired_change": "paired question bootstrap 95%", "seed": 42, "resamples": 10000},
                  "purpose": suite["purpose"], "runs": runs, "max_length": max_length,
                  "dtype": str(dtype), "quantization": "none", "device": device,
                  "tf32": {"matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                           "cublas_override_env": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")},
                  "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
                  "note": "Qwen QLoRA adapter evaluated on an unquantized base; differs from its notebook's NF4 baseline."}
    (output / "evaluation_config.json").write_text(json.dumps(freeze, indent=2))
    (output / "requirements_freeze.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"])) + "\n")
    (output / "evaluation_utils.py").write_text(Path(__file__).read_text())
    for source in sources[1:]:
        (output / source.name).write_bytes(source.read_bytes())

    def synchronize():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    summaries = []
    qa_samples = {}
    for run in runs:
        scratch = run.get("kind") == "scratch"
        if scratch:
            from src.scratch_harness import ScratchHarness
            from src.tokenizer import tokenizer_from_spec
            model_config = json.loads((Path(run["run_dir"]) / "model/config.json").read_text())
            if max_length > model_config["context_length"]:
                raise ValueError("Choose a common context no larger than the scratch model context.")
            tokenizer = tokenizer_from_spec(model_config["tokenizer"])
        else:
            tokenizer = AutoTokenizer.from_pretrained(run["adapter"])
        if not scratch and tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if not scratch:
            tokenizer.padding_side = "left"
        for question in suite["questions"]:
            length = len(tokenizer.encode_ordinary(qa_prompt(question))) if scratch else len(tokenizer(qa_prompt(question), add_special_tokens=False)["input_ids"])
            if length + 48 > max_length:
                raise ValueError(f"Question {question['id']} exceeds the shared context budget for {run['label']}.")
        for mode in ("baseline", "adapted"):
            tasks = make_tasks(suite_path)
            model = wrapper = None
            try:
                if scratch:
                    wrapper = ScratchHarness(run["run_dir"], mode, device, max_length,
                                             checkpoint_file=run.get('checkpoint_file') if mode == 'adapted' else None)
                    model = wrapper.model
                else:
                    model = load_base(run["model_id"], run["model_sha"], device, "none", dtype)
                    if max_length > model.config.max_position_embeddings:
                        raise ValueError("Evaluation context exceeds model capacity.")
                    if mode == "adapted":
                        model = PeftModel.from_pretrained(model, run["adapter"], is_trainable=False)
                    model.eval()
                    model.config.use_cache = True
                    wrapper = FinancialHFLM(pretrained=model, tokenizer=tokenizer, batch_size=1,
                                   max_length=max_length, add_bos_token=False)
                synchronize()
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = simple_evaluate(
                    model=wrapper, tasks=tasks, num_fewshot=0, log_samples=True,
                    apply_chat_template=False, bootstrap_iters=1000,
                    random_seed=42, numpy_random_seed=42, torch_random_seed=42,
                    fewshot_random_seed=42,
                )
                synchronize()
                seconds = time.perf_counter() - start
                metrics = result["results"]
                questions = result.get("samples", {}).get("financial_qa", [])
                if len(questions) != len(suite["questions"]):
                    raise ValueError("Incomplete QA samples; cannot compute paired evaluation.")
                for question in questions:
                    question.update(answer_metrics(question['filtered_resps'][0], question['doc']['answers'], question['acc']))
                qa_samples[(run['label'], mode)] = questions
                qa_stats = qa_summary(questions)
                row = {"model": run["label"], "model_id": run["model_id"], "mode": mode,
                           'checkpoint_choice': run.get('selected_checkpoint', {}).get('choice'),
                           "protocol_id": PROTOCOL_ID,
                           "normalized_amount_accuracy": qa_stats['normalized_amount_accuracy']['accuracy'],
                           "format_compliance": qa_stats['format_compliance']['accuracy'],
                           "qa_ci95_low": qa_stats['acc']['ci95'][0], "qa_ci95_high": qa_stats['acc']['ci95'][1],
                           "normalized_ci95_low": qa_stats['normalized_amount_accuracy']['ci95'][0],
                           "normalized_ci95_high": qa_stats['normalized_amount_accuracy']['ci95'][1],
                           "suite_sha256": digest,
                           "bits_per_byte": metrics["financial_prose"]["bits_per_byte,none"],
                           "qa_accuracy": metrics["financial_qa"]["acc,none"],
                           "seconds": seconds, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None,
                           "model_parameters": sum(p.numel() for p in model.parameters()),
                           "document_count": len(suite["documents"]), "question_count": len(suite["questions"]),
                           "dtype": str(dtype),
                           "baseline_kind": "random_initialization" if scratch else "pretrained"}
                if not all(math.isfinite(row[k]) for k in ("bits_per_byte", "qa_accuracy")):
                    raise ValueError("Non-finite evaluation scores.")
                summaries.append(row)
                run_output = output / f"{run['label']}_{mode}"
                run_output.mkdir()
                (run_output / "qa_analysis.json").write_text(json.dumps(qa_stats, indent=2, allow_nan=False))
                (run_output / "harness_results.json").write_text(json.dumps(
                    result, indent=2, ensure_ascii=False, default=str))
                with (run_output / "samples.jsonl").open("w") as handle:
                    for task_name, samples in result.get("samples", {}).items():
                        for sample in samples:
                            handle.write(json.dumps(dict(task=task_name, **sample), ensure_ascii=False, default=str) + "\n")
                with (output / "comparison.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(summaries)
                (output / "comparison.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
                print(json.dumps(row, indent=2))
            finally:
                del wrapper, model, tasks
                clear_device(device)
    paired = []
    for run in runs:
        baseline, adapted = [r for r in summaries if r["model"] == run["label"]]
        paired.append({"model": run["label"],
                           "protocol_id": PROTOCOL_ID,
                           "qa_paired": paired_summary(qa_samples[(run['label'], 'baseline')], qa_samples[(run['label'], 'adapted')]),
                           "qa_accuracy_change": adapted["qa_accuracy"] - baseline["qa_accuracy"],
                           "bits_per_byte_change": adapted["bits_per_byte"] - baseline["bits_per_byte"]})
    (output / "improvement.json").write_text(json.dumps(paired, indent=2, allow_nan=False))
    return summaries

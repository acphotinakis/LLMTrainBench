import json
import tempfile
import unittest
from pathlib import Path

from src.financial_eval import normalized_hash
from src.run_artifacts import RunArtifacts
from src.training_data import (
    create_sample,
    export_hdf5,
    import_colab_sample,
    load_sample,
    token_blocks,
)


class LocalTrainingTests(unittest.TestCase):
    def test_config_budget_override_and_cpu_quantization_guard(self):
        from src.local_finetune import device_settings, parse_args

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"epochs": 1, "grad_accum": 4}))
            args = parse_args(["--config", str(config), "--max-steps", "2"])
            self.assertIsNone(args.epochs)
            self.assertEqual(args.max_steps, 2)
            self.assertEqual(args.grad_accum, 4)
            with self.assertRaises(ValueError):
                device_settings("cpu", "nf4")

    def test_cuda_without_bf16_uses_fp32_unless_nf4(self):
        from unittest.mock import patch

        import torch

        from src.local_finetune import device_settings

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(device_settings("cuda", "none"), ("cuda", "none", torch.float32))
            self.assertEqual(device_settings("cuda", "auto"), ("cuda", "nf4", torch.float16))
            self.assertEqual(device_settings("cuda", "nf4"), ("cuda", "nf4", torch.float16))
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(device_settings("cuda", "none"), ("cuda", "none", torch.bfloat16))
            self.assertEqual(device_settings("cuda", "nf4"), ("cuda", "nf4", torch.bfloat16))

    def rows(self):
        return [{"source": f"Document {i} revenue was ${i + 10} million. " * 10,
                 "dataset": "synthetic"} for i in range(20)]

    def test_sample_is_immutable_disjoint_and_excludes_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            excluded = {normalized_hash(self.rows()[0]["source"])}
            sample = create_sample(self.rows(), path, count=10, eval_fraction=0.2,
                                   excluded=excluded, source_id="test", source_revision="abc")
            self.assertEqual(len(sample["documents"]), 10)
            self.assertFalse(excluded & {d["sha256"] for d in sample["documents"]})
            self.assertEqual(len([d for d in sample["documents"] if d["split"] == "eval"]), 2)
            with self.assertRaises(FileExistsError):
                create_sample(self.rows(), path, count=10)
            sample["documents"][0]["text"] = "tampered"
            path.write_text(json.dumps(sample))
            with self.assertRaises(ValueError):
                load_sample(path)

    def test_failed_sampling_leaves_no_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            with self.assertRaises(ValueError):
                create_sample([], path, count=10)
            self.assertFalse(path.exists())

    def test_import_keeps_notebook_document_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = create_sample(self.rows(), root / "original.json", count=10)
            cached = {"settings": {"dataset_id": "example/data", "eval_fraction": 0.05, "seed": 42,
                                   "max_doc_chars": 32768, "min_chars": 80,
                                   "shuffle_buffer": 1000, "max_scanned_rows": 30000},
                      "dataset_sha": "a" * 40, "documents": original["documents"], "sampling": {}}
            (root / "colab.json").write_text(json.dumps(cached))
            imported = import_colab_sample(root / "colab.json", root / "imported.json", set())
            self.assertEqual(imported["documents"], original["documents"])
            with self.assertRaises(ValueError):
                import_colab_sample(root / "colab.json", root / "bad.json",
                                    {original["documents"][0]["sha256"]})

    def test_packing_and_hdf5_use_identical_membership(self):
        import h5py

        class Tokenizer:
            eot_token = 0
            n_vocab = 64

            def encode_ordinary(self, text):
                return [1] * len(text.split())

        with tempfile.TemporaryDirectory() as tmp:
            sample = create_sample(self.rows(), Path(tmp) / "sample.json", count=10)
            docs = [d for d in sample["documents"] if d["split"] == "train"]
            blocks, stats = token_blocks(docs, lambda text: [1] * len(text.split()), 0, 8)
            self.assertEqual(stats["packed_tokens"], len(blocks) * 8)
            destination = Path(tmp) / "hdf5"
            export_hdf5(sample, destination, Tokenizer(), {"type": "test"})
            with h5py.File(destination / "train.h5") as handle:
                self.assertEqual(len(handle["tokens"]), stats["tokens"])
                self.assertEqual(handle["tokens"].attrs["sample_sha256"], sample["sample_sha256"])

    def test_export_hdf5_batch_parallel_matches_single(self):
        import h5py

        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec

        tok = tokenizer_from_spec(DEFAULT_TOKENIZER)
        with tempfile.TemporaryDirectory() as tmp:
            sample = create_sample(self.rows(), Path(tmp) / "sample.json", count=10)
            out_batched = Path(tmp) / "hdf5_batched"
            export_hdf5(sample, out_batched, tok, DEFAULT_TOKENIZER, batch_size=3, num_threads=4)
            for split, filename in (("train", "train.h5"), ("eval", "val.h5")):
                expected = []
                for doc in sample["documents"]:
                    if doc["split"] == split:
                        expected.extend(tok.encode_ordinary(doc["text"]) + [tok.eot_token])
                with h5py.File(out_batched / filename) as handle:
                    self.assertEqual(handle["tokens"][:].tolist(), expected)

    def test_prepare_skips_existing_jsonl_and_hdf5_when_ready(self):
        from src.tokenizer import DEFAULT_TOKENIZER, tokenizer_from_spec
        from src.training_data import _hdf5_outputs_ready

        tok = tokenizer_from_spec(DEFAULT_TOKENIZER)
        with tempfile.TemporaryDirectory() as tmp:
            sample = create_sample(self.rows(), Path(tmp) / "sample.json", count=10)
            hdf5_dir = Path(tmp) / "hdf5"
            self.assertFalse(_hdf5_outputs_ready(hdf5_dir, sample["sample_sha256"]))
            export_hdf5(sample, hdf5_dir, tok, DEFAULT_TOKENIZER)
            self.assertTrue(_hdf5_outputs_ready(hdf5_dir, sample["sample_sha256"]))
            self.assertFalse(_hdf5_outputs_ready(hdf5_dir, "wrong-sha"))

    def test_run_files_are_incremental_and_environment_needs_no_pip(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = RunArtifacts.create(tmp, {"kind": "scratch"}, run_name="run_test")
            run.log({"step": 1, "training_input_tokens": 8})
            self.assertEqual(json.loads((run.path / "trainer_log.json").read_text())[0]["step"], 1)
            self.assertTrue((run.path / "requirements_freeze.txt").read_text())
            with self.assertRaises(FileExistsError):
                RunArtifacts.create(tmp, {}, run_name="run_test")

    def test_tiny_peft_train_resume_and_reload(self):
        import os

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        from src.local_finetune import parse_args, run_inference, train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            vocab = {"<eos>": 0, "<unk>": 1, "Document": 2, "revenue": 3,
                     "was": 4, "million": 5, ".": 6, "$": 7}
            raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
            raw.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>",
                                                unk_token="<unk>", pad_token="<eos>")
            tokenizer.save_pretrained(base)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16,
                                               intermediate_size=32, num_hidden_layers=1,
                                               num_attention_heads=2, num_key_value_heads=1,
                                               max_position_embeddings=256, eos_token_id=0, pad_token_id=0))
            model.save_pretrained(base)
            sample = root / "sample.json"
            create_sample(self.rows(), sample, count=10)
            device = os.environ.get("LOCAL_TRAINING_TEST_DEVICE", "cpu")
            flags = ["--model-id", str(base), "--sample", str(sample), "--device", device,
                     "--output-dir", str(root / "runs"), "--allow-no-evaluation",
                     "--block-size", "16", "--grad-accum", "2", "--max-steps", "2",
                     "--eval-blocks", "1", "--eval-every", "1", "--save-every", "1"]
            path = train(parse_args(flags))
            metrics = json.loads((path / "metrics.json").read_text())
            self.assertEqual(metrics["training"]["training_input_tokens"], 64)
            performance = [row for row in json.loads((path / "trainer_log.json").read_text())
                           if "perf_train_tokens_per_second" in row]
            self.assertTrue(performance)
            self.assertEqual(performance[-1]["step"], 2)
            self.assertEqual(performance[-1]["perf_effective_batch"], 2)
            self.assertGreater(performance[-1]["perf_train_tokens_per_second"], 0)
            self.assertEqual(metrics["training"]["supervised_targets"], 60)
            self.assertGreater(metrics["training"]["evaluation_input_tokens"], 0)
            self.assertTrue((path / "adapter" / "adapter_model.safetensors").exists())
            self.assertEqual(json.loads((path / 'checkpoints/checkpoint-2/token_counts.json').read_text())['optimizer_steps'], 2)
            from src.experiments import Experiment
            self.assertEqual(Experiment('validation_test', directory=root / 'unused').checkpoint('qwen', {'path': str(path)}).name, 'checkpoint-2')
            import torch
            from safetensors.torch import load_file

            saved_adapter = load_file(path / "adapter/adapter_model.safetensors")
            train(parse_args(flags + ["--resume", str(path / "checkpoints/checkpoint-2")]))
            finalization = json.loads((path / "metrics.json").read_text())["training"]
            self.assertTrue(finalization["resume_finalization_only"])
            self.assertEqual(finalization["optimizer_steps"], 2)
            self.assertEqual(finalization["training_input_tokens"], 64)
            restored_adapter = load_file(path / "adapter/adapter_model.safetensors")
            self.assertTrue(all(torch.equal(value, restored_adapter[key]) for key, value in saved_adapter.items()))
            resume = flags.copy()
            resume[resume.index("--max-steps") + 1] = "3"
            resume += ["--resume", str(path / "checkpoints" / "checkpoint-2")]
            self.assertEqual(train(parse_args(resume)), path)
            totals = json.loads((path / "token_counts.json").read_text())
            self.assertEqual(totals["training_input_tokens"], 96)
            self.assertTrue(run_inference(path / "adapter", "Document revenue", device, 2))
            if device == "cpu":
                from src.financial_eval import build_suite, evaluate_runs, load_runs
                suite = build_suite([{"source": "A different enterprise reported $50 million in revenue. " * 2}],
                                    set(), "local", 1, 1)
                suite_path = root / "suite.json"
                suite_path.write_text(json.dumps(suite))
                runs, excluded = load_runs({"tiny": path}, checkpoint='best')
                self.assertEqual(runs[0]['selected_checkpoint']['choice'], 'best')
                summary = evaluate_runs(runs, suite_path, root / "evaluation", excluded,
                                        max_length=256, device="cpu")
                self.assertEqual(len(summary), 2)
                self.assertEqual(summary[0]['protocol_id'], 'financial_amount_v2')
                self.assertIn('normalized_amount_accuracy', summary[0])
                paired = json.loads((root / 'evaluation/improvement.json').read_text())
                self.assertIn('ci95', paired[0]['qa_paired']['acc'])
                self.assertTrue((root / "evaluation" / "comparison.csv").exists())
                evidence = json.loads((root / 'evaluation/training_summary.json').read_text())
                self.assertEqual(evidence['runs'][0]['training_input_tokens'], 96)
                self.assertLessEqual(evidence['runs'][0]['selected_optimizer_steps'], 3)

    def test_scratch_artifacts_resume_and_harness(self):
        import subprocess
        import sys

        from src.financial_eval import build_suite, evaluate_runs, load_runs
        from src.tokenizer.bpe import BPETokenizer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_path = root / "sample.json"
            sample = create_sample(self.rows(), sample_path, count=10)
            tokenizer = BPETokenizer.train("small test", 257)
            export_hdf5(sample, root / "h5", tokenizer, tokenizer.to_dict())
            flags = [sys.executable, "scripts/train_scratch.py", "--preset", "tiny",
                     "--arch", "modern", "--device", "cpu", "--steps", "2", "--batch-size", "1",
                     "--train-path", str(root / "h5/train.h5"), "--dev-path", str(root / "h5/val.h5"),
                     "--data-sample", str(sample_path), "--allow-no-evaluation", "--sample", "",
                     "--run-root", str(root / "runs"), "--checkpoint-every", "1",
                     "--final-eval-iters", "1", "--set", "t_eval_iters=1",
                     "--set", "n_embed=16", "--set", "n_head=2", "--set", "n_blocks=1",
                     "--set", "context_length=512", "--set", "t_context_length=8"]
            result = subprocess.run(flags, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            run = next((root / "runs").glob("run_*"))
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertEqual(metrics["baseline"]["kind"], "random_initialization")
            self.assertEqual(metrics["training"]["training_input_tokens"], 16)
            flags[flags.index("--steps") + 1] = "3"
            result = subprocess.run(flags + ["--resume", str(run / "checkpoints/checkpoint_step_00000001.pt")],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(json.loads((run / "token_counts.json").read_text())["training_input_tokens"], 24)
            from src.checkpoint import load_checkpoint
            self.assertEqual(load_checkpoint(run / "model/model.pt")["steps"], 3)
            suite = build_suite([{"source": "An unrelated entity reported $50 million of revenue this year. " * 2}],
                                set(), "local", 1, 1)
            suite_path = root / "suite.json"
            suite_path.write_text(json.dumps(suite))
            runs, excluded = load_runs({"scratch": run}, checkpoint='best')
            self.assertTrue(Path(runs[0]['checkpoint_file']).is_file())
            summary = evaluate_runs(runs, suite_path, root / "evaluation", excluded, 512, "cpu")
            self.assertEqual(len(summary), 2)
            from unittest.mock import patch

            from streamlit.testing.v1 import AppTest

            from ui.financial_results import (
                aggregate_results,
                load_collection,
                paired_changes,
            )

            data = load_collection([root / "evaluation"])
            self.assertEqual(data.issues, [])
            self.assertEqual(data.rows[0]["baseline_kind"], "random_initialization")
            self.assertIsNone(paired_changes(data.rows)[0]["memory_change_gib"])
            self.assertTrue(all(r["peak_allocated_gib"] is None for r in aggregate_results(data)))
            with patch("ui.financial_results.RESULTS_ROOT", root), patch(
                "ui.financial_results.discover_tests", return_value=[root / "evaluation"]
            ), patch("ui.financial_results.DEFAULT_RUN", root / "evaluation"):
                app = AppTest.from_file(str(Path("ui/financial_dashboard.py").resolve())).run(timeout=20)
                self.assertFalse(app.exception)
                app.selectbox(key="evaluation_test").set_value("All tests").run()
                self.assertFalse(app.exception)

    def test_scratch_ddp_two_ranks_on_cpu(self):
        import os
        import socket
        import subprocess
        import sys

        from src.tokenizer.bpe import BPETokenizer

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_path = root / "sample.json"
            sample = create_sample(self.rows(), sample_path, count=10)
            tokenizer = BPETokenizer.train("small test", 257)
            export_hdf5(sample, root / "h5", tokenizer, tokenizer.to_dict())
            flags = [
                sys.executable, "scripts/train_scratch.py", "--preset", "tiny",
                "--arch", "modern", "--device", "cpu", "--steps", "2",
                "--batch-size", "1", "--grad-accum", "2",
                "--train-path", str(root / "h5/train.h5"),
                "--dev-path", str(root / "h5/val.h5"),
                "--data-sample", str(sample_path), "--allow-no-evaluation",
                "--sample", "", "--run-root", str(root / "runs"),
                "--checkpoint-every", "2", "--final-eval-iters", "1",
                "--set", "t_eval_iters=1", "--set", "n_embed=16",
                "--set", "n_head=2", "--set", "n_blocks=1",
                "--set", "context_length=512", "--set", "t_context_length=8",
            ]
            procs = []
            for rank in range(2):
                env = {
                    **os.environ,
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": str(port),
                    "WORLD_SIZE": "2",
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "GLOO_SOCKET_IFNAME": "lo0",
                }
                procs.append(subprocess.Popen(flags, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for rank, proc in enumerate(procs):
                stdout, stderr = proc.communicate(timeout=30)
                self.assertEqual(proc.returncode, 0, f"rank {rank} failed:\n{stderr}\n{stdout}")
            runs = list((root / "runs").glob("run_*"))
            self.assertEqual(len(runs), 1)
            run = runs[0]
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertEqual(metrics["training"]["training_input_tokens"], 64)
            run_cfg = json.loads((run / "run_config.json").read_text())
            self.assertEqual(run_cfg["config"]["world_size"], 2)


if __name__ == "__main__":
    unittest.main()

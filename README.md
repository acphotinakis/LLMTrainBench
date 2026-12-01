# LLM Flow

Compare a decoder-only transformer trained from scratch with Qwen2.5, Pythia,
and SmolLM2 adapted to the same financial documents. Adaptation uses next-token
prediction with LoRA/QLoRA: **continued pretraining**, not instruction tuning.
Each model uses its own tokenizer and the same document splits.

The workflow is: **download corpus → freeze a test suite → prepare training data
→ train models → select completed runs → evaluate → view results**.

## 1. Set up

Use Python 3.11+ and `uv`. Run all commands from the repository root.

```bash
uv sync --extra eval --extra ui
```

On Linux with an NVIDIA GPU, include the CUDA extra for Qwen's NF4 quantization:

```bash
uv sync --extra eval --extra ui --extra cuda
```

`uv run` selects the project environment; activation and system `pip` are not
required. Include the relevant extras when running commands below, since `uv`
can remove optional packages omitted from a later invocation.

| Device | Selection | Local LoRA precision |
|---|---|---|
| Apple Silicon GPU | `--device mps` | FP32, unquantized |
| NVIDIA GPU | `--device cuda` | Native BF16, otherwise FP16 |
| CPU | `--device cpu` | FP32, unquantized |

`--device auto` selects CUDA, then MPS, then CPU. CUDA being unavailable on a Mac
is expected; MPS uses its Apple GPU. CPU still handles loading and tokenization.

## 2. Download the financial corpus

```bash
uv run python scripts/data_download.py --max_train_files 23 --workers 8
```

The source is `alwaysgood/financial-english-source-corpus`. Raw shards go to
`data/financial-english-source-corpus/raw/`. The downloader also creates
`partitioned/` splits; the shared-sample workflow below reads **raw/** and creates
its own splits. Skip this step if the required raw shards already exist. Finish
all downloads before freezing suites or sampling, since source fingerprints
include shard names and sizes.

## 3. Freeze held-out evaluation data

For a fresh experiment, choose one size; the examples below use **medium**.
These are evaluation sizes, separate from training sample sizes.

| Config size | Test passages / questions | Training / validation documents | Scratch preset | LoRA budget |
|---|---:|---:|---|---|
| `small` | 20 / 20 | 2,850 / 150 | `tiny` | 50 optimizer steps |
| `medium` | 200 / 100 | 28,500 / 1,500 | `13m` | 100 optimizer steps |
| `large` | 1,000 / 500 | 285,000 / 15,000 | `77m` | 1 epoch |

```bash
uv run python scripts/build_suite.py --config configs/suites/medium.json
```

This bootstrap command creates
`llm_flow_evaluation/suites/financial_medium_v1/{suite,freeze}.json` **before
training**. Preparation excludes documents from every frozen suite present.
Keep suites unchanged so all models take the same test.

If models already exist, use their completed-run manifest instead of bootstrap:

```bash
uv run python scripts/build_suite.py \
  --runs configs/experiments/evaluation_runs.json \
  --output-dir llm_flow_evaluation/suites/financial_medium_v1 \
  --documents 200 --questions 100 --scan-rows 300000
```

This checks training/validation overlap. Existing suites are verified, not
replaced. If they overlap a selected run, create a new suite directory and
reevaluate all models. Exact hashes do not detect near duplicates or original
base-model pretraining contamination.

## 4. Prepare shared training data

```bash
uv run python scripts/prepare_data.py --config configs/data/medium.json
```

Outputs:

```text
data/shared/financial_sample_30k_v1.json       document text, splits, hashes
data/shared/financial_sample_30k_v1/          (same directory, without .json)
  train.jsonl                               raw training text
  valid.jsonl                               raw validation text
  hdf5/train.h5                             tokens for scratch training
  hdf5/val.h5
```

The sample removes duplicates, unsuitable text, and frozen evaluation documents,
then reserves 5% for validation. Fine-tuning retokenizes its text for each model;
scratch training uses HDF5 and the matching `--data-sample` provenance.

For small or large experiments, change `medium` consistently in the suite, data,
scratch, and fine-tuning config paths. Samples are 3k, 30k, and 300k documents.
Large preparation uses more RAM/disk and retains sampled text in memory. Sampling
fails if the scan budget cannot yield enough usable documents. Existing samples
with different settings need a new filename and matching config paths.

## 5. Train the models

To automate suite creation, data preparation, and training for **all three sizes**:

```bash
bash scripts/run_all_training.sh --dry-run
bash scripts/run_all_training.sh --smoke
bash scripts/run_all_training.sh
```

Run these as separate choices: dry-run previews commands, smoke uses two training
steps per model, and the full run uses each LoRA config's budget (large uses one
epoch) and the scratch presets' budgets. Smoke still prepares the full requested
data sizes. Add `--download` if the raw corpus is missing, or `--device mps` to
require the Apple GPU. NVIDIA multi-GPU example:

```bash
bash scripts/run_all_training.sh --device cuda --gpus 2 --grad-accum 4
```

The script freezes all suites before sampling any size, trains jobs sequentially,
and stops on errors. Existing samples must pass the expanded suite exclusions;
if they do not, use new sample/config paths rather than disabling the audit.
Per-device microbatch defaults to 1 and accumulation to 8. Use `--batch-size`,
`--grad-accum`, or `--scratch-steps` to override. Scratch context is set to 512
for later shared evaluation. It leaves precision at the trainers' defaults.
Outputs are grouped under `runs/batch_<id>/<size>/<model>/`, the console log under
`logs/batch_<id>/`, and explicit `evaluation_runs.json` manifests are written for
each size after all training succeeds. Pass those manifests to the evaluator;
the script does not launch evaluation or replace the default run manifest.

Run jobs sequentially on one device. Outputs use separate timestamped directories
under `runs/`. Downloaded Hugging Face weights are cached automatically; optionally
prefetch them first:

```bash
uv run hf download Qwen/Qwen2.5-1.5B
uv run hf download EleutherAI/pythia-410m
uv run hf download HuggingFaceTB/SmolLM2-360M
```

### Train our transformer from scratch

```bash
uv run python scripts/train_scratch.py \
  --config configs/scratch/medium.json \
  --steps 1000 --batch-size 4 \
  --set context_length=512 --set t_context_length=512 \
  --eval-every 100 --checkpoint-every 100 \
  --final-eval-iters 20 --set t_eval_iters=20
```

The context overrides make the medium model compatible with the 512-token shared
evaluation below. Unmodified small/medium scratch configs have a 128-token model
context; that can be too short for QA prompts. Preset names are labels, not exact
parameter counts for every architecture; use the printed parameter count.

For an end-to-end smoke test, replace `--steps 1000` with `--steps 2`, evaluation
and checkpoint intervals with 2 and 1, and both evaluation iteration counts with
2. Keep the 512-token context if evaluating alongside the other models.
Two steps test execution, not language-model quality.

### Adapt pretrained models

```bash
uv run --extra cuda python scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json
uv run python scripts/finetune_lora.py --config configs/experiments/medium/pythia_410m.json
uv run python scripts/finetune_lora.py --config configs/experiments/medium/smollm2_360m.json
```

On a Mac, the CUDA extra adds no bitsandbytes package and Qwen runs ordinary LoRA.
On Linux CUDA, Qwen's `quantization: auto` selects NF4. Pythia/SmolLM2 use
unquantized LoRA. Qwen 0.5B is also available via `qwen25_05b.json` in each size
folder; it is a separate model from the notebook's current 1.5B selection.

Append these flags to any fine-tuning command for a smoke test:

```text
--max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2
```

CLI flags override config defaults. To train through a full sample, use
`--epochs 1` instead of a fixed step budget. More documents alone do not increase
processed tokens at fixed steps. Small/medium/large configs also change sequence
length, LoRA rank, and budget; they are different recipes, not just data sizes.

Fine-tuning prints a compact `[perf]` report every 10 optimizer steps and at the
final step, and saves the statistics in `trainer_log.json`. It shows average
step time and actual global training tokens/second over the reporting window,
elapsed time since the first training step, effective batch, device, and current
GPU tensor/Metal allocation. Training timings exclude evaluation/checkpoint
pauses; elapsed time includes them. CUDA/CPU Metal memory is N/A. Measurements
synchronize the GPU at step boundaries, adding some overhead. Use `--perf-every 5`
for more frequent reports or `--perf-every 0` to disable timing/reporting.

### One GPU and multiple GPUs

For **one NVIDIA GPU**, append `--device cuda` to either training command. For
scratch mixed precision, also pass `--amp`; FP16-only GPUs need `--amp-dtype fp16`.
For Apple GPU training, append `--device mps`. On Mac the scratch `--amp` flag is
disabled; local PEFT training uses FP32. Scratch profiling is available with
`--profile`, which synchronizes phases and adds overhead.

Scratch training supports one NVIDIA GPU:

```bash
uv run python scripts/train_scratch.py \
  --config configs/scratch/medium.json --device cuda --amp
```

For **multiple NVIDIA GPUs**, both scratch and LoRA trainers support
`torchrun` / DistributedDataParallel (DDP). For example, scratch training on four
GPUs on one machine:

```bash
uv run torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  scripts/train_scratch.py \
  --config configs/scratch/medium.json --device cuda --amp
```

These scratch commands retain the config's 128-token context; add the context
overrides from the scratch example above for 512-token evaluation compatibility.

For LoRA on two GPUs:

```bash
nvidia-smi -L
uv run --extra cuda torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  scripts/finetune_lora.py \
  --config configs/experiments/medium/qwen25_15b.json \
  --device cuda --batch-size 1 --grad-accum 4
```

Set the process count to the number of GPUs allocated on that machine. Substitute
Pythia/SmolLM2 configs to distribute their training. Each GPU holds a replica;
this does not pool memory. Effective batch is microbatch × accumulation × GPU
count: `1 × 4 × 2 = 8`, matching the medium single-GPU recipe. Changing that batch
changes optimization and tokens processed per step. This formula applies to both
trainers; scratch `--batch-size` is also per rank.

Scratch DDP uses NCCL on CUDA (`cuda:LOCAL_RANK`) or Gloo on CPU. Ranks stride
over separate sequence indices when enough data is available; intermediate
gradient-accumulation batches use `no_sync()`. Evaluation loss is averaged across
ranks and token counts include all ranks. Rank zero creates the run, writes
metrics/checkpoints, and generates samples. Checkpoints save the unwrapped model,
with resolved run/resume state shared across ranks and process groups cleaned up
on exit. Single-device CUDA, MPS, and CPU execution remains supported; distributed
MPS is rejected.

Two-rank CPU/Gloo scratch training is covered by tests, including one rank-zero
run directory, recorded world size, and global token accounting. CUDA/NCCL
multi-GPU execution has not been tested locally on macOS.

**Do not launch `evaluate_models.py` with `torchrun`.** Evaluation scores models
sequentially on one selected device. Data preparation is CPU work.

## 6. Select completed runs and evaluate

Copy the template, then replace every placeholder with the exact completed run
folder printed/saved by training. Remove entries for models not yet trained.
Copy only when creating or intentionally replacing the manifest; this command
overwrites its previous selections.

```bash
cp configs/experiments/evaluation_runs.example.json configs/experiments/evaluation_runs.json
```

Example manifest structure (replace timestamps):

```json
{
  "scratch": "runs/scratch_modern/run_YOUR_TIMESTAMP",
  "qwen": "runs/qwen25_15b_financial_lora/run_YOUR_TIMESTAMP",
  "pythia": "runs/pythia_410m_financial_lora/run_YOUR_TIMESTAMP",
  "smollm2": "runs/smollm2_360m_financial_lora/run_YOUR_TIMESTAMP"
}
```

The CLI uses explicit runs, not the latest run automatically. All selected runs must use the
same source revision; use the same shared sample for controlled comparisons.

```bash
uv run --extra eval python scripts/evaluate_models.py \
  --runs configs/experiments/evaluation_runs.json \
  --suite llm_flow_evaluation/suites/financial_medium_v1/suite.json \
  --device auto --context 512
```

Use `--device cuda` for one NVIDIA GPU or `--device mps` for Apple GPU. Context
must fit every model and each QA prompt plus 48 generated tokens. The evaluator
verifies the frozen hash and rejects training/validation overlap.
Success prints **`Saved evaluation:`** and the results directory. A failure can
leave partial results; check for both baseline/adapted rows per selected model.

- **Bits per byte:** lower is better; scores identical prose across tokenizers.
- **QA accuracy:** higher is better; this suite tests literal dollar-amount
  extraction, not broad financial reasoning.
- Scratch baseline = random initialization; adapted = trained scratch weights.
  PEFT baseline = pretrained base; adapted = base plus adapter.
- Raw token perplexities across different tokenizers are not directly comparable.
  Evaluation duration/memory are not controlled inference-speed or training-cost
  benchmarks. Use saved token counts to report training exposure.

## 7. Open the UI

Full workflow: Home, Data, Train from scratch, Fine-tune models, Evaluate, and
Financial Results:

```bash
uv run --extra eval --extra ui --extra cuda python -m streamlit run ui/app.py
```

Results viewer only (no model loading or GPU required):

```bash
uv run --extra ui python -m streamlit run ui/financial_dashboard.py
```

Open the printed URL, normally `http://localhost:8501`. The Evaluate page launches
background scoring; use Refresh status, inspect the log, then open Financial
Results. The viewer reads local files; it does not sync Google Drive.

| Saved location | Contents / UI use |
|---|---|
| `runs/<model>/run_<timestamp>/` | Training config, split manifest, metrics, logs, token counts, environment, status, checkpoints |
| Scratch `model/` | Full `model.pt`, random-initialization weights, config, tokenizer specification |
| Fine-tuned `adapter/` | Adapter weights/config and tokenizer; requires the recorded base model |
| `llm_flow_evaluation/suites/<suite>/` | Frozen passages/questions and integrity hash |
| `llm_flow_evaluation/results/run_<timestamp>/comparison.json` | Dashboard summaries and paired score changes |
| Results `<label>_<mode>/samples.jsonl` | Answer explorer and passage BPB scores |
| Results `evaluation_config.json` | Protocol, selected runs, revisions, device, precision |
| `logs/ui_jobs/` | UI job records, launch manifests, process logs |

CPU/MPS CUDA-memory measurements remain blank. Training alone does not create
comparison charts; evaluation must finish first.

## Colab alternative

Open and run cells in order in a single NVIDIA GPU runtime; restart after package
installation if needed, then mount Drive:

- [Qwen2.5-1.5B QLoRA](notebooks/qwen25_financial_qlora_colab.ipynb)
- [Pythia-410M LoRA](notebooks/pythia_410m_financial_lora_colab.ipynb)
- [SmolLM2-360M LoRA](notebooks/smollm2_360m_financial_lora_colab.ipynb)
- [Financial evaluation](notebooks/evaluate_financial_models_colab.ipynb)

Training notebooks use TRL's `SFTTrainer` on raw prose; that class name does not
make the task instruction tuning. They detect native BF16 or use FP16 and are
not restricted to A100 by name. Pythia and SmolLM2 reuse a Drive sample cache;
Qwen's sampling is separate. Align document splits before claiming a controlled
comparison. The Colab evaluator covers pretrained-model pairs; use the local
Python evaluator for scratch integration. Its pinned environment differs from
the local harness stack. Download Drive suites/results into the corresponding
local directories to view them in the dashboard.

## Verify and preserve experiments

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

Tests include tiny CPU train/save/reload/evaluation and UI checks, not full-scale
GPU experiments. Some dashboard tests require the original downloaded pilot
results; deleting those fixtures causes failures unrelated to training.

Without that saved pilot fixture, run the remaining checks with:

```bash
uv run --extra eval --extra ui python -m unittest \
  tests/test_evaluation_page.py tests/test_financial_eval.py \
  tests/test_financial_workflow.py tests/test_local_training.py \
  tests/test_model_entrypoints.py tests/test_stage_page.py tests/test_suite_cli.py
```

The reported verification for the scratch DDP change ran these 30 tests
successfully, including the two-rank CPU test; it excluded
`tests/test_financial_dashboard.py` because its `DEFAULT_RUN` fixture was absent.

To start a new experiment, use new timestamped runs and immutable sample/suite
names. Stop jobs before clearing outputs. Preserve `data/`, frozen suites, configs,
and the Hugging Face cache. Archive `runs/`, evaluation `results/`, and
`logs/ui_jobs/` only when their experiments are no longer needed; update the run
manifest afterward. Never remove frozen suites just to reset training.

# LLM Flow

[![AI Ready](https://img.shields.io/badge/AI--Ready-yes-brightgreen?style=flat)](https://github.com/johnpapa/ai-ready)

LLM Flow is an MGIS 489 project exploring how a language model trained from scratch compares with open-source models adapted to the same financial text corpus. The current implementation uses Python and PyTorch, with local training on an Apple Silicon MacBook Pro with 48 GB of unified memory.

The repository includes data preparation, classic and modern transformer architectures, checkpoint management, training diagnostics, and modules for post-training and inference. Scratch-model training is underway. Adapting open-source models and completing a shared evaluation are the next steps; comparative results are not yet available.

## Project goals

1. Prepare financial text with separate training and validation splits.
2. Train our own decoder-only language model using next-token prediction.
3. Fine-tune selected open-source models on the same underlying training data.
4. Evaluate the models together on held-out tasks, comparing quality, training cost, inference speed, and memory use.

Adaptation to raw corpus text is continued pretraining; supervised instruction tuning requires instruction/response examples. Each model will use its appropriate tokenizer with the same source-text splits. Raw per-token losses from different tokenizers will not be treated as directly comparable.

## Setup

Run commands from the repository root using Python 3.11 or newer.

```bash
uv sync
source .venv/bin/activate
```

For local evaluation and optional UI tools:

```bash
uv sync --extra eval --extra ui
```

On a Linux CUDA machine, use `uv sync --extra cuda` for bitsandbytes. Distributed CUDA jobs can use `torchrun` ; CPU/MPS training is single process. CUDA and DDP paths require validation on NVIDIA hardware, which was not available locally.

The project runs scripts directly rather than installing a `llm_flow` package. Dependencies include the scratch-training stack, PEFT, and Accelerate. Add dependencies with `uv add PACKAGE` ; use `uv run python SCRIPT.py` to select the project environment explicitly. A uv environment need not contain pip, so a bare `pip3` may resolve to system Python. Use `uv sync --extra eval` for local harness evaluation, `--extra ui` for Streamlit, or `--extra cuda` for Linux bitsandbytes. The older `train` extra is not defined.

For pretrained-model LoRA on your computer and shared dataset preparation, follow the [local training guide](docs/LOCAL_TRAINING.md). It saves notebook-style run artifacts under `runs/` , supports MPS/CUDA/CPU, and excludes frozen evaluation documents before sampling.

## Prepare one shared document sample

On a fresh checkout or after deleting all evaluation artifacts, freeze a holdout
before preparing any training samples:

```bash
uv run python scripts/build_suite.py \
  --bootstrap \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/financial_local_v1
```

### Evaluation suite sizes

The suite builder defaults to 20 passages and 20 questions: a small pilot, not
minimum counts. `--scan-rows` limits candidate corpus rows searched, not the
number evaluated. These evaluation sizes are separate from training sample sizes.

| Size | Passages | Questions | Purpose |
|---|---:|---:|---|
| Small | 20 | 20 | Verify the pipeline |
| Medium | 200 | 100 | Development comparisons |
| Large | 1,000 | 500 | Broader extraction evaluation |

For a fresh start before training, choose one of the following instead of the
default bootstrap command above.

Small:

```bash
uv run python scripts/build_suite.py \
  --bootstrap \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/financial_small_v1 \
  --documents 20 --questions 20 --scan-rows 100000
```

Medium:

```bash
uv run python scripts/build_suite.py \
  --bootstrap \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/financial_medium_v1 \
  --documents 200 --questions 100 --scan-rows 300000
```

Large:

```bash
uv run python scripts/build_suite.py \
  --bootstrap \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/financial_large_v1 \
  --documents 1000 --questions 500 --scan-rows 1000000
```

If models already exist, replace `--bootstrap` with
`--runs configs/experiments/evaluation_runs.json` using a manifest containing every
run in the comparison. This audits their training and validation exclusions.
If only training samples exist, bootstrap does not audit them; regenerate or
validate those samples against the new frozen suites before training. Larger
suites increase coverage of literal dollar-amount extraction; they do not add
broad financial reasoning tasks. Keep the chosen suite frozen and use it for
every model. Training preparation excludes documents from all suites present
under `llm_flow_evaluation/suites/`.


### Training sample sizes

Then run one of the preparation commands below. Bootstrap does not audit past
training runs; if models already exist, use the suite builder's `--runs` mode
instead. Keep `llm_flow_evaluation/suites/` when clearing experiment outputs.
If a holdout was deleted, restore its original files when comparing old runs;
a newly bootstrapped suite does not reproduce the old test. Existing samples
that overlap a new holdout must be regenerated under a new sample filename.

The default source is the existing local raw Parquet directory. Every training
sample excludes the source-document hashes from all frozen suites found under
`llm_flow_evaluation/suites/`. That directory is required unless explicitly using
`--allow-no-evaluation` for synthetic/smoke data. Exact hash checks do not remove
near duplicates or related excerpts.

Choose a sample size below. Each command creates the shared document sample,
train/validation JSONL exports, and HDF5 data for scratch training. Counts use
the default 5% validation split:

| Size | Total documents | Training documents | Validation documents |
|---|---:|---:|---:|
| Small | 3,000 | 2,850 | 150 |
| Medium | 30,000 | 28,500 | 1,500 |
| Large | 300,000 | 285,000 | 15,000 |

Small — smoke tests and short experiments:

```bash
uv run python scripts/prepare_data.py \
  --sample data/shared/financial_sample_3k_v1.json \
  --sample-docs 3000 \
  --max-scanned-rows 30000 \
  --shuffle-buffer 10000 \
  --hdf5-dir data/shared/financial_sample_3k_v1/hdf5
```

Medium — development experiments (the local model configs' default sample):

```bash
uv run python scripts/prepare_data.py \
  --sample data/shared/financial_sample_30k_v1.json \
  --sample-docs 30000 \
  --max-scanned-rows 300000 \
  --shuffle-buffer 10000 \
  --hdf5-dir data/shared/financial_sample_30k_v1/hdf5
```

Large — broader corpus coverage:

```bash
uv run python scripts/prepare_data.py \
  --sample data/shared/financial_sample_300k_v1.json \
  --sample-docs 300000 \
  --max-scanned-rows 2300000 \
  --shuffle-buffer 10000 \
  --hdf5-dir data/shared/financial_sample_300k_v1/hdf5
```

Scan limits are upper bounds; sampling stops when enough usable documents are
found or the source ends. Duplicates, short/invalid text, and frozen evaluation
documents do not count toward the requested sample. The large sample requires
more RAM and disk because preparation retains selected text and writes multiple
exports. If an existing sample has different settings, choose a new filename
and matching output directory, such as `_v2`.

Point all models in a comparison at the same selected sample using `--sample`
or their local JSON configs. Scratch training also needs the matching HDF5 paths
and `--data-sample`. Increasing the sample does not increase token exposures at
a fixed step budget; increase `--max-steps` or use `--epochs 1` for the local
fine-tuning scripts to train over more data.

This produces an immutable, hashed sample with document-level train/eval
membership, `train.jsonl` and `valid.jsonl` text exports, and optional HDF5 files
for the scratch model. All trainers use the same sample file. Reusing a sample
checks its content hash, settings, and evaluation exclusions. Use a new filename
when changing sample size or sampling settings. A `.lock` file prevents concurrent
cache writers; an interrupted writer can leave a lock that must be inspected
before retrying. The sample itself is atomically published.

The local source revision is a fingerprint of shard names and sizes, not a Hub
Git revision. Selected document contents are protected by their own hashes and
the sample content hash. HDF5 exports record that sample hash and tokenizer spec.
Existing HDF5 files are not overwritten. The old full-corpus HDF5 files have no
document provenance and cannot be assumed to use these new splits.

The JSONL exports contain raw text. Each pretrained model retokenizes the sample
with its own tokenizer; scratch HDF5 uses the repository tokenizer. Raw corpus
text stays in `data/`, while run manifests contain document hashes and labels.

To reuse the exact existing Colab split, download its shared cache to a local
file and import it instead of sampling new documents:

```bash
uv run python scripts/prepare_data.py \
  --import-colab-cache data/shared/financial_sample_v1_colab.json \
  --sample data/shared/financial_sample_colab_import.json \
  --hdf5-dir data/shared/financial_sample_colab_import/hdf5
```

This preserves each document's train/eval membership and the recorded Hub
revision, while checking hashes and evaluation exclusions. Set the trainer's
`--sample` to the imported local sample file.

## Notebook-matched local entry points

After preparing the shared sample, run any of these from the repository root:

| Notebook model | Local script | Default config |
|---|---|---|
| Qwen2.5-1.5B | `scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json` | `configs/experiments/medium/qwen25_15b.json` |
| Pythia-410M | `scripts/finetune_lora.py --config configs/experiments/medium/pythia_410m.json` | `configs/experiments/medium/pythia_410m.json` |
| SmolLM2-360M | `scripts/finetune_lora.py --config configs/experiments/medium/smollm2_360m.json` | `configs/experiments/medium/smollm2_360m.json` |

```bash
uv run python scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json
uv run python scripts/finetune_lora.py --config configs/experiments/medium/pythia_410m.json
uv run python scripts/finetune_lora.py --config configs/experiments/medium/smollm2_360m.json
```

Run these separately. Each config uses automatic CUDA/MPS/CPU selection, the same
shared sample, and a separate model-specific run root. Defaults are a 100-step
pilot with 1,024-token blocks, microbatch 1 and gradient accumulation 8. Use
`--epochs 1` to replace that step budget with one epoch, or `--max-steps 2
--eval-every 2 --save-every 1 --eval-blocks 2` for a smoke run.

Qwen uses NF4 on CUDA and ordinary LoRA on MPS/CPU; Pythia and SmolLM2 use ordinary
LoRA everywhere. NVIDIA quantized training needs the CUDA dependency extra above.
The Qwen notebook currently selects **1.5B**, so its entry point defaults to that
size. The existing `configs/experiments/medium/qwen25_05b.json` remains available explicitly.
Every entry point accepts `--config` to replace its default file and CLI flags
to override individual settings. All three save the run artifacts listed below.

## Fine-tune Qwen 0.5B locally

Start with a short run:

```bash
uv run python scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json \
  --config configs/experiments/medium/qwen25_05b.json \
  --max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2
```

Then start a new one-epoch run:

```bash
uv run python scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json \
  --config configs/experiments/medium/qwen25_05b.json
```

CLI flags override JSON defaults. Specify either `--epochs` or `--max-steps`.
The 0.5B config above selects one epoch. Set `--device auto` for automatic
CUDA/MPS/CPU selection. `--device cpu` is useful for tiny local tests. MPS NF4
requests are rejected rather than silently moved to another device.

SmolLM2 (Llama) and Pythia (GPT-NeoX) use checked model-specific LoRA projection
names. Their dedicated entry points select their matching output directories:

```bash
uv run python scripts/finetune_lora.py --config configs/experiments/medium/smollm2_360m.json --device mps --epochs 1
```

The entry points share the implementation in
`src/local_finetune.py`. Source model revisions are resolved to immutable Hub
SHAs. Local model directories instead receive a content fingerprint and must
remain unchanged for inference/evaluation.

## Fine-tuning across multiple GPUs

The shared local trainer includes CUDA distributed data parallel (DDP) support
through `torchrun`. This path has not yet been validated on actual multi-GPU
hardware. Apple MPS training remains single process.

Check the GPUs visible on the NVIDIA machine and install the CUDA dependencies:

```bash
nvidia-smi -L
uv sync --extra cuda
```

Launch one process per GPU. The following command requires **10 visible NVIDIA
GPUs on one machine**; replace `10` with the number you intend to use:

```bash
uv run torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=10 \
  scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json \
  --device cuda \
  --batch-size 1 \
  --grad-accum 1 \
  --max-steps 100 \
  --output-dir ./outputs/qwen_financial_qlora
```

`--nproc-per-node` counts GPU processes, not GPU cores. Each GPU holds a model
replica and processes a different portion of the training data; this trainer
does not pool GPU memory or shard the model across devices. For a single A100,
use the ordinary `uv run python` command. The Pythia and SmolLM2 entry points
support the same launch pattern.

The global effective batch size is:

```text
batch-size × grad-accum × number of GPU processes
```

In the example, this is `1 × 1 × 10 = 10` sequences per optimizer step. At
1,024 tokens per sequence and 100 steps, the nominal budget is 1,024,000 token
exposures, compared with 819,200 for the default effective batch of 8. Increasing
the GPU count while keeping the other settings fixed changes the training
budget and optimization behavior. Record the global batch when comparing runs;
the saved run config includes world size, and token counts record actual work.

Start with a distributed smoke test by replacing the budget flags with
`--max-steps 2 --eval-every 2 --save-every 1 --eval-blocks 2`. Confirm successful
training, evaluation, checkpoint saving, and adapter reload before a longer run.
Rank zero writes the shared run artifacts under the selected output root.

See the [PyTorch torchrun documentation](https://docs.pytorch.org/docs/main/distributed/elastic/run.html)
for process-count and single-node launch details.

## Run artifacts

```text
runs/<model>_financial_lora/run_<timestamp>/
  run_config.json
  split_manifest.json
  data_stats.json
  baseline_metrics.json
  metrics.json
  trainer_log.json
  token_counts.json
  requirements_freeze.txt
  run_status.json
  checkpoints/checkpoint-<step>/
  adapter/
    adapter_config.json
    adapter_model.safetensors
    tokenizer files
    run_config.json
```

Environment snapshots use installed-package metadata, so pip need not be present.
Configurations and logs are saved progressively. Status changes distinguish
initialization, training, saved weights, complete runs, and failures. Tokens seen
in training, supervised targets, and evaluation are counted separately. The
counts include repeated exposures and actual partial batches, not nominal budgets.

Intermediate Trainer checkpoints include optimizer/scheduler/RNG state and token
counts. To resume, repeat the matching model, sample, batch, rank, seed, and
adapter settings, adding:

```text
--resume runs/<model>/run_<timestamp>/checkpoints/checkpoint-50
```

Use the full checkpoint, not `adapter/`. A new total step/epoch target is allowed;
it changes the remaining learning-rate schedule. Token counts resume from the
selected checkpoint, rather than counting work from any discarded later branch.

Reload an adapter for local inference:

```bash
uv run python scripts/finetune_lora.py --config configs/experiments/medium/qwen25_15b.json \
  --device mps --inference-only runs/<model>/run_<timestamp>/adapter \
  --prompt "The company's operating cash flow increased because"
```

## Scratch training

The existing trainer now creates the same root artifacts automatically. Use the
prepared HDF5 files and the matching sample for auditable document membership:

```bash
uv run python scripts/train_scratch.py --preset 77m --arch modern \
  --device mps \
  --train-path data/shared/financial_sample_30k_v1/hdf5/train.h5 \
  --dev-path data/shared/financial_sample_30k_v1/hdf5/val.h5 \
  --data-sample data/shared/financial_sample_30k_v1.json \
  --checkpoint-every 100
```

Outputs go to `runs/scratch_modern/run_<timestamp>/`. The final weights,
configuration, tokenizer specification, and random-initialization weights live in
`model/`. Its baseline is explicitly random initialization, not a pretrained base.
The scratch loop keeps its fixed-step training budget. `--final-eval-iters` controls
the final evaluation length for smoke runs; default is 200 batches per split.

`--resume latest` selects the latest scratch checkpoint under the same run root.
An explicit checkpoint path is also supported. The current scratch iterator
restarts its data ordering on resume, which is recorded in the log; this is not
bit-for-bit continuation. Model, optimizer, and token counts are restored.

Old HDF5 files can still train, but those runs are labeled as lacking document
provenance and are rejected by contamination-audited evaluation. Legacy checkpoints
without the new run metadata must be resumed using the earlier trainer version.

## Evaluate local runs

Copy `configs/experiments/evaluation_runs.example.json` to `local_runs.json`, replacing
every placeholder with an explicit completed run directory. Remove entries for
models you have not trained yet. The template does not automatically select the
latest checkpoint. Reuse the same manifest for suite building and evaluation.

`configs/experiments/evaluation_runs.json` pins the completed local Qwen 0.5B and
Pythia runs available when this workflow was configured. It intentionally omits
scratch and SmolLM2 until their completed artifacts are available. Paths are
machine-local; verify them and add the remaining runs before a four-model study.

Build a new held-out pilot suite directly from the raw Parquet corpus recorded
in the selected training runs. Its shard-name/size fingerprint must match:

```bash
uv run python scripts/build_suite.py \
  --runs local_runs.json \
  --output-dir llm_flow_evaluation/suites/financial_local_v1 \
  --documents 20 --questions 20 --scan-rows 100000
```

Use `--parquet-dir PATH` to specify the raw shard directory explicitly. For a
separately prepared JSONL file, `--source-jsonl PATH` accepts records with a
`source` field; that file must already exist. Candidates must come from the raw
corpus, not just the sampled training data.
The CLI excludes all selected training and validation document hashes. Omit
both source flags to use the recorded local directory, or stream the selected
runs' pinned Hugging Face dataset revision when no local directory exists.
The JSONL source revision is
the caller's responsibility. Existing suites are verified and overlap-audited,
never overwritten; use a new folder for changed counts or content. Exact hash
exclusion does not detect near duplicates. The generated questions test literal
dollar-amount extraction, not broad reasoning.

Evaluate the new suite with `scripts/evaluate_models.py`, passing the same
manifest and the generated `suite.json` path. The default output root is now
`llm_flow_evaluation/results`, which the dashboard discovers automatically.
An existing frozen suite can be reused directly if its overlap audit passes.

Create a JSON file mapping labels to explicit run folders, for example:

```json
{
  "qwen": "runs/qwen25_05b_financial_lora/run_YOUR_TIMESTAMP",
  "scratch": "runs/scratch_modern/run_YOUR_TIMESTAMP"
}
```

Then run:

```bash
uv run --extra eval python scripts/evaluate_models.py \
  --runs local_runs.json \
  --suite llm_flow_evaluation/suites/financial_local_v1/suite.json \
  --device mps --context 512
```

Choose a common context no larger than the smallest model's capacity and large
enough for every QA prompt plus 48 generated tokens. Overlong prompts fail instead
of silently truncating. Each selected run must have matching source-data revision
metadata; the test suite may use a different revision, but is checked for exact
training/validation document overlap. Scratch likelihood requests require a
stable context/continuation token boundary; rolling text and the pilot's greedy
generation tasks are supported.

The local evaluation extra uses harness 0.4.13 to support the installed
Transformers 5.x API. The older standalone Colab evaluation notebook retains its
pinned environment. Record versions when comparing their outputs. Local evaluation
records source/package snapshots, model settings, per-example responses, and
baseline-to-trained metrics. Scratch baselines are labeled random initialization.

## Verification

View saved evaluations (the viewer does not launch training or evaluation jobs):

See the [financial evaluation guide](FINANCIAL_EVALUATION.md#local-results-dashboard)
for the files supplying each dashboard view and the full training-to-results flow.

```bash
uv run --extra ui python -m streamlit run ui/financial_dashboard.py
```

The full control panel is `ui/app.py`. Its Evaluate page selects completed runs
from `runs/` and `configs/experiments/evaluation_runs.json`, selects a frozen suite,
and launches the financial evaluator in the background. Start the control panel
with `uv run --extra eval --extra ui python -m streamlit run ui/app.py` so the
job inherits evaluation dependencies. Use Refresh status to update the log or
Stop evaluation to terminate the job. A successful log ends with `Saved evaluation:`;
an ended process without that marker may have partial results. The Financial
Results page uses the same viewer. Scratch baselines are random initialization; pretrained baselines are
the original model. Unavailable CUDA memory measurements remain blank on CPU/MPS.

The simplified navigation is Home, Data, Train from scratch, Fine-tune models,
Evaluate, and Financial Results. Data launches frozen-suite and shared-sample
preparation. The two training pages invoke the current scratch and pretrained
model scripts, with two-step smoke tests enabled by default. They expose command
previews, logs, refresh, and stop controls. Legacy SFT, reward, DPO, PPO, GRPO, and
chat pages are outside this navigation; their source code remains available.

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

Small local tests exercise shared-data exclusions and integrity, token packing,
PEFT train/save/resume/reload, scratch artifacts and resume, and real harness
evaluation. These checks do not constitute a full financial training experiment.



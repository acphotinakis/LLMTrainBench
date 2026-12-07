# LLM Flow

Compare a transformer trained from scratch with Qwen2.5, Pythia, and SmolLM2
adapted to the same financial documents. Adaptation is next-token **continued
pretraining using LoRA/QLoRA**, not instruction tuning.

Experiments now own their data, frozen test, training attempts, and evaluation
selections. There is no need to maintain a separate evaluation-path manifest.

## 1. Set up and download data

Use Python 3.11+ and run from the repository root with `uv`:

```bash
uv sync --extra eval --extra ui
uv run python scripts/data_download.py --max_train_files 23 --workers 8
```

For NVIDIA NF4 training on Linux, include `--extra cuda` when syncing/running.
Raw shards are saved under `data/financial-english-source-corpus/raw/`. Skip the
download if they already exist; finish downloading before preparing experiments.
The downloader also writes `partitioned/`, but experiments sample from `raw/`.

## 2. Create and prepare a named experiment

```bash
uv run python scripts/experiment.py init financial_medium_v1 --size medium
uv run python scripts/experiment.py prepare financial_medium_v1
```

`init` snapshots the recipe configs into one `experiment.json`. `prepare` freezes
held-out questions **first**, then samples training/validation text excluding
frozen holdouts, and exports HDF5 tokens for scratch training. It checks legacy
and other named experiments' available holdouts too. Models share document
splits, with separate model-specific tokenization.

| Size | Training / validation documents | Test passages / questions | Scratch preset | LoRA budget |
|---|---:|---:|---|---|
| `small` | 2,850 / 150 | 20 / 20 | `tiny` | 50 updates |
| `medium` | 28,500 / 1,500 | 200 / 100 | `13m` | 100 updates |
| `large` | 285,000 / 15,000 | 1,000 / 500 | `77m` | 1 epoch |

Use `--size small` for a pipeline test. Recipes also vary sequence length and
LoRA rank. More data alone does not increase tokens trained at fixed updates.
Large preparation retains text in memory and requires more RAM/disk.

Recipes come from `configs/data/`, `configs/suites/`, `configs/scratch/`, and
`configs/experiments/<size>/`. Experiment scratch models use a 512-token context
so they can share evaluation prompts. Prepare before training; data preparation
is locked after attempts are registered. Use a new name to change the experiment.

Default models are `scratch`, `qwen` (Qwen2.5-1.5B), `pythia` (410M), and
`smollm2` (360M). Customize at creation, for example:

```bash
uv run python scripts/experiment.py init financial_small_v1 \
  --size small --models scratch qwen05b pythia smollm2
```

`qwen05b` selects Qwen2.5-0.5B. Names, paths, and registries are machine-local;
keep the experiment at its original location.

## 3. Train model attempts

Run each model separately on one device:

```bash
uv run python scripts/experiment.py train financial_medium_v1 --model scratch
uv run --extra cuda python scripts/experiment.py train financial_medium_v1 --model qwen
uv run python scripts/experiment.py train financial_medium_v1 --model pythia
uv run python scripts/experiment.py train financial_medium_v1 --model smollm2
```

`auto` selects NVIDIA CUDA, then Apple MPS, then CPU. Set `--device mps`,
`--device cuda`, or `--device cpu` explicitly if desired. Qwen uses NF4 on CUDA
when its recipe requests automatic quantization, otherwise ordinary LoRA on
MPS/CPU. Pythia and SmolLM2 use ordinary LoRA. Mac PEFT training uses FP32;
CUDA uses native BF16 or FP16. Unavailable CUDA on a Mac is expected.

Append `--steps 2 --batch-size 1` for a smoke test. The actual model config is
saved for every attempt; two steps verify execution, not model quality.
Override a budget or batch without editing the experiment:

```bash
uv run python scripts/experiment.py train financial_medium_v1 \
  --model qwen --device mps --steps 100 --batch-size 2 --grad-accum 4
```

Fine-tuning prints `[perf]` throughput, step time, effective batch, and memory
reports every 10 updates and at the end. These are also in `trainer_log.json`.
Direct `scripts/finetune_lora.py` supports `--perf-every` to adjust that frequency.

### Single and multiple GPUs

One NVIDIA GPU:

```bash
uv run --extra cuda python scripts/experiment.py train financial_medium_v1 \
  --model qwen --device cuda --nproc 1
```

Multiple NVIDIA GPUs on one machine:

```bash
nvidia-smi -L
uv run --extra cuda python scripts/experiment.py train financial_medium_v1 \
  --model qwen --device cuda --nproc 2 --batch-size 1 --grad-accum 4
```

The orchestrator launches `torchrun` internally and registers one attempt.
Scratch training also supports DDP:

```bash
uv run python scripts/experiment.py train financial_medium_v1 \
  --model scratch --device cuda --nproc 4 --batch-size 1 --grad-accum 2
```

Set `--nproc` to the GPU count allocated on that machine. Global batch is
microbatch × accumulation × processes; both examples use 8 sequences per update.
GPUs hold replicas, not pooled memory. CUDA uses NCCL; CPU distributed tests use
Gloo. Distributed MPS is rejected. CPU/Gloo scratch DDP is tested; real NVIDIA
multi-GPU execution has not been validated locally.

Do not run `torchrun` around `experiment.py` itself. Preparation is CPU work and
evaluation scores models sequentially on one device. Advanced direct trainer
flags, including scratch `--amp`, remain available outside orchestration.

### Batch training into experiments

`run_all_training.sh` now uses named experiments by default, including both
Qwen sizes. It initializes `financial_small_v1`, `financial_medium_v1`, and
`financial_large_v1`, freezes all suites before sampling, and registers every
model attempt. Use a fresh prefix if those names already belong to other recipes:

```bash
mkdir -p logs
nohup bash scripts/run_all_training.sh \
  --experiment-prefix cloud_financial \
  --device cuda --gpus 10 --batch-size 1 --grad-accum 1 \
  --scratch-steps 1000 --scratch-batch-size 8 --scratch-grad-accum 1 \
  --scratch-eval-every 100 --scratch-checkpoint-every 100 \
  --scratch-final-eval-iters 20 --scratch-eval-iters 20 \
  > logs/run_all_training.log 2>&1 &
```

Outputs are `experiments/cloud_financial_<size>_v1/`, with the usual registry,
data, attempt configs, and `runs/<model>/attempt_*` folders. Models run sequentially
and use all allocated GPUs for each job. Add `--download` if raw data is absent.
Check the plan without launching jobs using `--dry-run`. For a very small test,
use `--smoke --sizes small --experiment-prefix smoke_batch --device mps`;
smoke mode uses 20 documents, two test questions, tiny scratch dimensions, and
two optimizer updates. Pretrained models still load their actual base weights.

To restart, repeat the **same command/options** with `--resume`. Completed models
are validated and skipped; incomplete attempts resume their newest complete
checkpoint under the same attempt ID. GPU count and resolved settings must match.
If there is no usable checkpoint, the incomplete attempt is recorded as failed
and a new attempt starts. Evaluated attempts cannot be resumed or overwritten.
For a specific incomplete attempt, use `experiment.py train NAME --model MODEL
--resume attempt_001` with its original options. Checkpoint resume is not a
promise of bit-for-bit data-order continuation for scratch training.

Training does not evaluate by default. Add `--evaluate`, or run:

```bash
make eval-seq EXPERIMENT_PREFIX=cloud_financial DEVICE=cuda
```

`make eval-parallel` scores the three experiments on visible GPUs 0/1/2 and
fails if any worker fails. Legacy `--resume-batch runs/batch_...` explicitly
delegates to `run_legacy_training.sh`, keeping the original `runs/` layout;
it does not migrate old artifacts. For legacy evaluation only, set
`make eval-seq BATCH_DIR=runs/batch_...`. Already-running jobs are not redirected.

## 4. Inspect and select attempts

```bash
uv run python scripts/experiment.py status financial_medium_v1
uv run python scripts/experiment.py select financial_medium_v1 \
  --model qwen --run attempt_002
```

Selection rules:

- Every training launch creates `attempt_001`, `attempt_002`, etc. for that model.
- The **first successful attempt** is selected automatically.
- Later successes never replace that selection automatically.
- Failed, running, incomplete, wrong-model, or wrong-sample attempts cannot be selected.
- Select explicitly using the command above or the Evaluate page's dropdown and button.

For the final comparison, select **one validation-best run per model**, not all
retained candidates. Inspect comparable groups, then select:

```bash
uv run python scripts/experiment.py rank financial_medium_v1 --model qwen
uv run python scripts/experiment.py select-best financial_medium_v1 --model qwen
```

Repeat for each model. Ranking uses final validation loss, never frozen test
scores. If multiple validation protocols exist, pass `--protocol HASH` from
`rank`; losses across different protocols are not mixed. Missing/non-finite
metrics and older stochastic scratch validation runs remain unranked.

### Retain the best 3–5 candidates

Retention applies per model and comparable validation protocol within this named
experiment/size. Default is top 3; `--keep 5` retains five. Cleanup is explicit:

```bash
uv run python scripts/experiment.py prune financial_medium_v1 --model qwen --keep 3
```

Review the `delete` list and then apply the exact preview's `plan_id`:

```bash
uv run python scripts/experiment.py prune financial_medium_v1 --model qwen \
  --keep 3 --apply --plan-id REPLACE_WITH_PREVIEW_PLAN_ID
```

Selected runs and runs referenced by saved evaluations are always preserved,
even if that exceeds the limit. Running, external/imported, and unranked runs
are also preserved. Only experiment-owned candidate folders are removed;
registry tombstones keep their validation metrics, resolved config path, and
removal reason. A stale preview is rejected. The UI offers the same explicit
validation selection and preview/apply cleanup. No artifacts are automatically
deleted when training finishes.

An existing completed run can be registered only if it uses this experiment's
exact sample hash and intended model:

```bash
uv run python scripts/experiment.py register financial_medium_v1 \
  --model qwen --run /absolute/path/to/completed/run
```

Legacy runs with different samples remain usable with the legacy evaluator; they
are not silently assigned to a new experiment. Existing files are not moved.

## 5. Evaluate the selected attempts

```bash
uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --device auto --context 512
```

By default **every configured model needs a selected completed attempt**. To
intentionally evaluate fewer models:

```bash
uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --models qwen pythia --device auto --context 512
```

The evaluator prints the exact attempts before scoring and saves a new immutable
selection snapshot, copied suite, and model-artifact hashes for each evaluation.
Changing selections later does not change earlier results. Model artifact changes
during scoring fail the evaluation. Success ends with **`Saved evaluation:`**;
failed evaluations retain their snapshot and failure status, possibly with partial
results. No run is chosen by its test score or by a directory timestamp.
Retaining three or five candidates does not expand the evaluation: only the
one selected attempt for each requested model is scored.

The frozen suite tests **financial prose BPB** (lower is better) and **literal
amount-extraction accuracy** (higher is better), not broad financial reasoning.
Scratch baseline means random initialization; adapter baseline means the original
pretrained model. Interpret within-model changes separately from final rankings.
Token perplexities across different tokenizers are not directly comparable.
Exact document exclusions do not detect near duplicates or original pretraining
contamination. Evaluation duration is not a controlled inference-speed benchmark.

New local evaluations use `financial_amount_v2`: a verified 48-new-token greedy
answer limit, separate strict/numerical accuracy and format compliance, 95%
accuracy intervals, paired change intervals/counts, and per-answer error categories.
The dashboard labels zero scores and offers a QA metric selector. Existing reports
stay unchanged; rerun evaluation (no retraining) for the new protocol. See
[scoring rules and uncertainty](docs/FINANCIAL_EVALUATION.md#qa-protocol-v2).

For cross-size comparisons, build/audit a common suite with `build_suite.py
--experiments NAME ...`, then pass `--suite PATH --compare-experiments NAME ...`
to evaluation. The dashboard blocks pooling incompatible suite/protocol IDs.
Small/medium/large are different recipes, not a controlled data-scaling study.
New training tracks validation-best inference snapshots separately from rotating
resume checkpoints; evaluation accepts `--checkpoint best|final` (default `final`).
Legacy runs without recorded best evidence require `final`. Evaluation bundles
include `training_summary.json` with measured exposure, validation results, curves,
checkpoint selection, and explicit missing fields for portable dashboards. See
the [shared-suite workflow](docs/FINANCIAL_EVALUATION.md#common-suite-across-training-sizes).

### Generate text from saved weights

To generate text directly from saved weights (on the machine holding them):

```bash
uv run python scripts/generate_text.py \
  --experiment cloud_financial_large_v1 --family scratch \
  --device auto --prompt "The company reported operating cash flow of" \
  --max-new-tokens 128
```

The same CLI supports `--family qwen05b|qwen|pythia|smollm2`, explicit
`--model PATH_OR_HF_ID`, `--checkpoint best|final`, and `--attempt attempt_002`.
Multiple GPUs can process different prompts (`--gpus N --prompts-file FILE`) or
shard Hugging Face weights (`--gpus N --parallel model`). Scratch uses replicas,
not weight sharding. See [generation commands](docs/LOCAL_TRAINING.md#generate-text).

## 6. Open the UI

```bash
uv run --extra eval --extra ui --extra cuda python -m streamlit run ui/app.py
```

The pages use **experiment → model attempts → evaluation**:

- **Home:** create an experiment and inspect its registry.
- **Data:** prepare the experiment's suite and shared sample.
- **Train from scratch / Fine-tune models:** launch registered attempts.
- **Evaluate:** select completed attempts, preview exact selections, launch evaluation.
- **Financial Results:** inspect saved scores, answers, and passage likelihoods.

Use Refresh status for job progress and Stop to terminate a running job. A changed
attempt dropdown only takes effect after clicking **Select attempt**.
The viewer needs no GPU and discovers both experiment and legacy result folders.
It reads local files; it does not sync Google Drive.

```text
experiments/<name>/
  experiment.json                    shared recipes and model definitions
  registry.json                      attempts, status, explicit selections
  data/                             sample.json, JSONL exports, hdf5/
  suite/                            frozen suite.json and freeze.json
  holdouts/                         snapshots used to exclude test documents
  attempt_configs/<model>/           resolved config per attempt
  runs/<model>/attempt_001/          model/ or adapter/, metrics, logs, checkpoints
  evaluations/eval_<timestamp>/
    selection.json                  selected attempts, settings, artifact hashes
    runs.json                       exact paths passed to scoring
    suite.json, freeze.json          copied test definition
    status.json                     running, complete, or failed
    results/                        comparison.json, samples, protocol snapshots
```

Dashboard summaries use `comparison.json`, answer/passage views use each
`<model>_<mode>/samples.jsonl`, and provenance uses `evaluation_config.json`.
CPU/MPS CUDA-memory readings stay blank. Training alone does not create scores.

## Colab, legacy tools, and tests

The [Colab guide](docs/COLAB_MODEL_COMPARISON.md) covers the three single-GPU
notebooks. Their TRL `SFTTrainer` runs continued pretraining on raw prose.
Pythia/SmolLM2 share a Drive sample; align Qwen's separate split before comparing.
The notebook evaluator does not include the local scratch adapter.

Direct scripts (`build_suite.py`, `prepare_data.py`, `train_scratch.py`,
`finetune_lora.py`, `evaluate_models.py`) remain available for existing workflows.
Their legacy `runs/`, `llm_flow_evaluation/`, and explicit manifests are preserved.
See [local training](docs/LOCAL_TRAINING.md) and
[evaluation](docs/FINANCIAL_EVALUATION.md) for details.

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

Tests cover selection rules, failure handling, snapshot stability, UI behavior,
and a real tiny CPU experiment from preparation through evaluation. Viewer tests
use synthetic fixtures instead of requiring downloaded pilot results.
Experiment artifacts are excluded from Git. Back up completed experiments before
cleaning; preserve their data, frozen suites, registry, and selected weights to
reproduce evaluations. Start a new named experiment instead of deleting holdouts.

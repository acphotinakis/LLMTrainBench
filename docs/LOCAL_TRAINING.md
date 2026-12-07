# Local financial training

New LoRA and scratch runs record validation-best inference snapshots under `best/`
and their fixed validation protocol in `checkpoint_selection.json`. Evaluation
accepts `--checkpoint best|final`; best requires recorded evidence and never uses
frozen test scores. Resume-checkpoint rotation preserves `best/`. Prior best
snapshots consume additional disk space. See the
[selection and portable evidence guide](FINANCIAL_EVALUATION.md#portable-training-evidence-and-bestfinal-weights).
Small/medium/large change multiple recipe settings and are not controlled scaling
experiments; hold model architecture, rank, learning rate, training context, and
evaluation suite fixed when studying training-budget effects.

The [README](../README.md) is the ordered command reference. New work uses named
experiments through `scripts/experiment.py`; direct trainer scripts remain
available for older runs and advanced flags.

## Generate text

`scripts/generate_text.py` loads project scratch checkpoints, PEFT/LoRA adapters,
local Hugging Face causal LMs, or Hub model IDs. Weights must be present on the
machine running inference; evaluation reports alone do not contain them. Hub
IDs may download weights. No evaluation dependencies are required for direct
`--model` inference. Standard pretrained model loading does not enable remote code.

```bash
# Selected scratch attempt; use --attempt attempt_002 to choose explicitly.
CUDA_VISIBLE_DEVICES=0 uv run python scripts/generate_text.py \
  --experiment cloud_financial_large_v1 --family scratch --device cuda \
  --prompt "The company reported operating cash flow of" --max-new-tokens 128

# Same loader for any completed pretrained-model attempt:
uv run python scripts/generate_text.py \
  --experiment cloud_financial_large_v1 --family qwen05b --device auto \
  --prompt "Revenue increased because" --max-new-tokens 128

# A checkpoint file, adapter directory, or HF ID can be passed directly:
uv run python scripts/generate_text.py \
  --model experiments/cloud_financial_large_v1/runs/scratch/attempt_002/model/model.pt \
  --device auto --prompt "The company reported" --temperature 0.8 --top-p 0.9
```

Use `--device mps` on Apple Silicon, `cpu` for CPU, or `auto` to choose CUDA,
then MPS, then CPU. Default decoding is greedy (`--temperature 0`); a positive
temperature enables sampling. `--checkpoint best` requires a run directory with
recorded validation-best evidence; `final` is the default. Raw continuation is
the default. `--chat` requires an HF tokenizer with a chat template.

**Multi-GPU replicas** split independent prompts across GPUs, with one whole
model per GPU. Create `prompts.jsonl` containing at least one prompt per GPU:

```json
{"prompt": "The company reported operating cash flow of"}
{"prompt": "Revenue increased during the quarter because"}
```

```bash
uv run python scripts/generate_text.py \
  --experiment cloud_financial_large_v1 --family scratch --device cuda \
  --gpus 2 --prompts-file prompts.jsonl --max-new-tokens 128 \
  --output exports/scratch_generations.jsonl
```

For ten GPUs, use `--gpus 10` and at least ten prompts. Launch this script
directly, **not through torchrun**. Workers use no DDP/NCCL collectives; results
are combined in original prompt order only after all workers succeed. Each
prompt's seed is the configured seed plus its original index.

**HF model sharding** spreads one model's layers across visible GPUs using
Accelerate's balanced device map. It is for memory capacity, not a guaranteed
speedup for one response. Small models may not use every GPU. The actual map is
printed and recorded; scratch weight sharding is unsupported.

```bash
uv run python scripts/generate_text.py \
  --experiment cloud_financial_large_v1 --family qwen --device cuda \
  --gpus 2 --parallel model --dtype float16 \
  --prompt "The company reported" --max-new-tokens 128
```

Output JSONL records include original prompt, completion, selected source,
device/dtype, sampling settings, sampled token count, and synchronized latency.
Token counts include EOS/stop tokens even when those markers are omitted from
text. Existing output files are never overwritten. Overlong prompts fail unless
`--truncate-prompt` is supplied. Scratch continuations roll their context window;
HF prompts plus answer budget must fit the model's context. Multi-GPU execution
requires free NVIDIA GPUs and CUDA; CPU/MPS support one device per invocation.

## Named experiments

```bash
uv run python scripts/experiment.py init financial_medium_v1 --size medium
uv run python scripts/experiment.py prepare financial_medium_v1
uv run python scripts/experiment.py train financial_medium_v1 --model qwen --device mps
uv run python scripts/experiment.py status financial_medium_v1
```

Creation snapshots recipes from `configs/data/`, `configs/suites/`,
`configs/scratch/`, and `configs/experiments/<size>/` into
`experiments/<name>/experiment.json`. Later edits to source recipe files do not
change that experiment. Definition changes after preparation are rejected;
create a new experiment to change data or models. Resolved overrides are saved
in `attempt_configs/<model>/<attempt>.json`.

Preparation freezes a test suite before sampling and saves `prepared.json`
with the definition, suite, and sample hashes. Available legacy and named
experiment holdouts are copied into `holdouts/`; their document hashes are
excluded from training and validation. Raw local source revisions fingerprint
shard names/sizes, not complete corpus contents. Selected texts carry hashes.
Exact exclusion does not detect near duplicates.

Each experiment owns `data/sample.json`, raw-text JSONL exports, and HDF5 files.
Exports are staged before publication and reused only after manifest/checksum
validation. HDF5 checks also verify token counts, tokenizer metadata, vocabulary,
and sample hash. Partial or corrupt exports are rebuilt on retry; older exports
without checksum manifests are regenerated once. Export locks prevent competing
writers; inspect stale locks after an abrupt process kill before retrying.
Scratch uses its matching HDF5 files and sample provenance; PEFT retokenizes text
for each base model. Recipes reserve 5% for validation. Data preparation stops
being available once attempts are registered, preventing accidental changes
under existing models.

| Recipe | Sample documents | Validation documents | Test passages/questions |
|---|---:|---:|---:|
| Small | 3,000 | 150 | 20/20 |
| Medium | 30,000 | 1,500 | 200/100 |
| Large | 300,000 | 15,000 | 1,000/500 |

Raw data must already be downloaded. Preparation retains sampled text in memory;
large samples require more RAM/disk. A sample cannot silently change size/settings.
Training budgets, sequence length, and adapter rank also vary across recipes.
A larger sample alone does not increase training tokens at a fixed step count.

## Attempts and selection

```bash
uv run python scripts/experiment.py train financial_medium_v1 \
  --model qwen --device mps --steps 2 --batch-size 1 --grad-accum 8

uv run python scripts/experiment.py select financial_medium_v1 \
  --model qwen --run attempt_002
```

Every launch records a separate attempt. The first completed successful attempt
becomes selected. Subsequent successes do not replace it. Failures remain in the
registry and cannot be selected. A completed artifact must match the intended
model and the exact sample hash. Same-model concurrent launches are rejected.
A successful trainer exit alone is insufficient: completion status, provenance,
and model artifacts are validated before registration succeeds.

`status` prints attempts and selections. A smoke test can be the first selected
attempt; explicitly select your longer successful run before the final study.
Test scores never choose attempts automatically. Missing models make the default
evaluation fail; `evaluate --models qwen pythia` explicitly permits a subset.

## Batch training and resume

`scripts/run_all_training.sh` now launches named experiments by default, including
both Qwen sizes. It initializes all sizes, freezes every suite, prepares shared
data, and trains the models sequentially. Use `--experiment-prefix cloud_financial`
for `experiments/cloud_financial_<size>_v1/`. Size, model set, smoke profile, and
raw source must match existing definitions; choose a new prefix otherwise.

Your existing `--gpus`, batch/accumulation, and scratch step/evaluation/checkpoint
options are forwarded. `--dry-run` prints without writing files. `--smoke` uses
20 documents (20% validation), two test questions, tiny scratch dimensions, and
two updates, while still loading full pretrained base weights. `--sizes small`
and `--models scratch` limit code-only tests. Add `--evaluate` to score selected
runs after training; evaluation is otherwise a separate step.

Repeat the same options with `--resume`: complete jobs are validated and skipped;
unfinished attempts resume the newest usable checkpoint without changing their
attempt ID. Settings and GPU count must match. Partial checkpoints are skipped;
without a usable checkpoint, a failed registry record is preserved and a fresh
attempt is started with a console message. Use `experiment.py train NAME --model
MODEL --resume attempt_001` for an explicit incomplete attempt. Resume history is
recorded. Scratch data order still restarts; bit-for-bit continuation is not
guaranteed. LoRA checkpoints already at their budget are finalized without an
extra optimizer update. Evaluated attempts cannot be modified in place.

Preparation reuse also audits newly available frozen holdouts, failing on overlap
rather than silently reusing a contaminated sample. Per-model kernel leases
prevent duplicate live training processes and release on process exit even if
their files remain. The global preservation lease serializes snapshot/cleanup
operations so parallel evaluations can safely save their selections.

Legacy `--resume-batch runs/batch_...` delegates to `run_legacy_training.sh`, keeping
the old layout. It does not migrate data or checkpoints into a new experiment.
Default Makefile evaluation uses named experiments; set
`EXPERIMENT_PREFIX=cloud_financial`, or `BATCH_DIR=runs/batch_...` only for legacy
evaluation. Parallel targets check every worker exit code.

## Validation ranking and retention

Use `experiment.py rank NAME --model MODEL` to inspect validation loss groups,
then `experiment.py select-best NAME --model MODEL` to commit the lowest final
validation loss. If groups differ, explicitly choose `--protocol HASH`. This
does not read frozen test results. Manual selection remains available.

PEFT comparability includes the sample/base revision, tokenizer block length,
evaluation shuffle seed and block count, device, precision, and quantization.
New scratch runs use fixed-seed validation batches (1729) while preserving the
training NumPy RNG state; their protocol includes context, batch/world size,
evaluation batch count, dimensions, device, tokenizer, and sample. Old stochastic
scratch validation metrics are not automatically ranked. No cross-model or
cross-protocol loss ranking occurs.

`experiment.py prune NAME --model MODEL --keep 3` previews cleanup. Keep may be
3, 4, or 5, per comparable group within the named experiment. Apply only after
reviewing the plan using `--apply --plan-id HASH`. Plans are recomputed and must
match exactly. Selected and evaluation-referenced runs are protected; running,
external/symlinked, and unranked runs are never deletion candidates. Protection
can exceed the requested count. Cleanup does not automatically run after training.

Deletion removes an owned attempt folder, preserving its registry tombstone,
validation summary, attempt config, timestamp, and removal reason. Failed runs
are not automatically deleted by this policy. A deletion failure is recorded as
`prune_failed`; an interrupted deletion can leave `pruning` and needs inspection.
Malformed evaluation references abort cleanup rather than risk deleting weights.
A preservation lock coordinates selection snapshots and deletion across named
experiments. Never remove locks while a process is still using them.

The Evaluate UI exposes validation groups, best-run selection, and cleanup
preview/apply. Retained candidates are alternatives; the final test still uses
one explicitly selected attempt per model.

## Hardware and throughput

`auto` chooses CUDA, MPS, then CPU. MPS and CPU PEFT training use unquantized FP32;
CUDA selects native BF16 or FP16. Qwen automatic quantization uses NF4 on CUDA;
install the Linux CUDA extra for bitsandbytes. Pythia/SmolLM2 use ordinary LoRA.

```bash
uv run --extra cuda python scripts/experiment.py train financial_medium_v1 \
  --model qwen --device cuda --nproc 2 --batch-size 1 --grad-accum 4
```

The orchestrator launches `torchrun` internally. Both scratch and PEFT support
CUDA DDP; scratch also has CPU/Gloo coverage. Use explicit `--device cuda` or
`--device cpu` with `--nproc > 1`. MPS distributed runs are rejected.
Effective batch is microbatch × accumulation × processes; the example uses 8.
Changing it changes optimization and token exposure. Actual CUDA/NCCL distributed
hardware has not been validated locally.

The PEFT `[perf]` report records average optimizer-step time, actual global
training tokens/second, elapsed time, effective batch, and memory in
`trainer_log.json`. Training step timing excludes evaluation/checkpoint pauses;
elapsed time includes them. GPU synchronization adds overhead. GPU allocations
are not utilization. For direct `finetune_lora.py`, `--perf-every N` controls
frequency and 0 disables it.

## Existing runs and direct scripts

No existing `runs/` or `llm_flow_evaluation/` files are moved. Register an existing
completed run only if it uses the new experiment's exact sample hash and model:

```bash
uv run python scripts/experiment.py register financial_medium_v1 \
  --model qwen --run /absolute/path/to/completed/run
```

Unrelated legacy samples cannot be relabeled as belonging to the new experiment.
Use the direct evaluator with an explicit manifest for such legacy comparisons.
No automatic migration or resampling of old experiments occurs.

Advanced direct commands remain valid:

```bash
uv run python scripts/train_scratch.py --config configs/scratch/medium.json --device mps
uv run python scripts/finetune_lora.py --config configs/experiments/medium/pythia_410m.json --device mps
```

These direct commands do not register experiment attempts. The experiment wrapper
exposes device, steps, batch/accumulation, process count, checkpoint resume,
evaluation/checkpoint intervals, and scratch AMP flags; other options remain
available through direct scripts. Direct scratch supports `--amp`,
`--amp-dtype`, `--profile`, and checkpoint resume. Preserve unwrapped checkpoint
formats and note that scratch resume restarts data order. Direct PEFT resume uses
a full Trainer checkpoint, not the final adapter folder.

## Artifacts, failures, and UI

Attempt folders contain `run_config.json`, `split_manifest.json`, `data_stats.json`,
baseline/final metrics, training logs, token counts, requirements, run status, and
checkpoints. Scratch exports full weights under `model/`; PEFT exports under
`adapter/` and still needs the recorded base model. Scratch baselines are random
initialization, not pretrained weights.

```bash
uv run --extra eval --extra ui --extra cuda python -m streamlit run ui/app.py
```

Home creates experiments; Data prepares them; training pages create attempts;
Evaluate selects attempts and launches scoring; Financial Results reads saved
exports. Use Refresh status and Stop for job control. Selection dropdowns require
an explicit Select attempt click. All experiment outputs are machine-local.

Exclusive lock files prevent overlapping registry/preparation writes. After an
abrupt process kill, inspect running processes and stale `.registry.lock` or
`.prepare.lock` files before retrying. A killed training attempt may remain marked
running; do not manually mark an incomplete artifact successful. A new experiment
is a safe way to restart after an unrecoverable interrupted attempt.

See [financial evaluation](FINANCIAL_EVALUATION.md) for immutable selection
snapshots, scoring outputs, and dashboard sources. Run checks with:

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

# Financial evaluation

New comparisons use **named experiments**. The experiment owns its frozen suite,
shared sample, model attempts, selected attempts, and evaluation history.
See the [README](../README.md) for the complete preparation/training sequence.

## Selection and orchestration

```bash
uv run python scripts/experiment.py status financial_medium_v1
uv run python scripts/experiment.py select financial_medium_v1 \
  --model qwen --run attempt_002

uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --device auto --context 512
```

`registry.json` records an explicit attempt per model. The first validated
successful attempt is selected automatically; later successes and failures never
replace it. Selection requires completed artifacts matching the experiment's
model and exact document sample. No timestamp search or highest-test-score rule
chooses a run. Choose an alternative using `select` or the UI's Select attempt
button. Dropdown changes alone do not commit a selection.

Default evaluation requires every configured model. A partial comparison is
explicit:

```bash
uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --models qwen pythia --device mps --context 512
```

Retaining the top 3–5 training runs does **not** evaluate all of them. Use
`experiment.py rank NAME --model MODEL` and `select-best` to choose one based on
comparable final validation loss, then evaluate the selected attempt. If several
validation protocols exist, select one explicitly with `--protocol HASH`.
Frozen test scores never determine retention or selection. New scratch validation
is deterministic; legacy stochastic validation is retained without automatic
ranking. Evaluation snapshots record the selection reason as well as the attempt.

Cleanup previews default to keeping three comparable candidates per model/group,
with selected and evaluation-referenced runs protected even above that limit.
Snapshots from failed/partial evaluations also protect their referenced weights.
Use `prune --keep 3` to preview and `--apply --plan-id HASH` to apply the same plan.
Existing evaluation snapshots and results are not rewritten by selection or cleanup.

The orchestrator validates selections and suite overlap, prints exact paths,
then creates a new evaluation directory. It snapshots selected attempt IDs/paths,
device/context, experiment/sample/suite hashes, and model artifact hashes before
scoring. The suite itself is copied. Changing the registry afterward cannot
rewrite the old evaluation's selection. Altered artifacts during scoring cause
failure. The frozen suite and underlying weights must be retained to reproduce
a run; snapshots are not copies of all model weights.

```text
experiments/<name>/
  experiment.json
  registry.json
  suite/suite.json
  suite/freeze.json
  runs/<model>/attempt_001/
  evaluations/eval_<timestamp>/
    selection.json
    runs.json
    suite.json
    freeze.json
    status.json
    results/
      evaluation_config.json
      comparison.json
      comparison.csv
      improvement.json
      training_summary.json
      requirements_freeze.txt
      evaluation_utils.py
      <model>_<baseline-or-adapted>/
        harness_results.json
        samples.jsonl
        qa_analysis.json
```

Success prints **Saved evaluation:** and writes `status: complete`. Exceptions
write `status: failed` while preserving snapshots and any partial exports. An
abrupt process kill can leave status running; inspect the log and processes.
A summary appearing in the dashboard alone does not prove a complete comparison.

## Common suite across training sizes

Small/medium/large are different recipes: architecture, LoRA rank, learning rate,
context, and training budget can change. They are **not a controlled data-scaling
study**. For a future scaling study, keep architecture, rank, learning rate,
training context, and test suite fixed; vary only the intended training budget.

For already prepared experiments, build a NEW common suite using their union of
training and validation exclusions (run where their data is available):

```bash
uv run python scripts/build_suite.py \
  --experiments cloud_financial_small_v1 cloud_financial_medium_v1 cloud_financial_large_v1 \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/cloud_common_v1 \
  --documents 1000 --questions 500 --scan-rows 1000000
```

Audit an existing candidate without modifying it:

```bash
uv run python scripts/experiment.py audit-suite cloud_financial_small_v1 \
  --experiments cloud_financial_medium_v1 cloud_financial_large_v1 \
  --suite llm_flow_evaluation/suites/cloud_common_v1/suite.json \
  --output logs/cloud_common_audit.json
```

The audit verifies freeze hash and source revision, revalidates prepared samples,
and checks all listed samples plus available registered run train/validation
manifests. Completed runs with missing manifests fail. An existing suite is never
assumed safe because of its name or previous scores. This checks exact documents,
not near duplicates or original base-pretraining contamination. Choose a new
audit filename when rerunning; existing audit files are not overwritten.

Evaluate every experiment using that exact suite and common context:

```bash
for size in small medium large; do
  CUDA_VISIBLE_DEVICES=0 uv run --extra cuda --extra eval python scripts/experiment.py \
    evaluate "cloud_financial_${size}_v1" --device cuda --context 512 \
    --checkpoint final \
    --suite llm_flow_evaluation/suites/cloud_common_v1/suite.json \
    --compare-experiments cloud_financial_small_v1 cloud_financial_medium_v1 cloud_financial_large_v1 \
    || break
done
```

### Restricting a suite to financial sources

`build_suite.py` takes rows in Parquet shard order, so without a filter one shard can
fill the whole suite (`cloud_common_v1`'s 1,000 passages are all
`high_quality_english_sentences`). Pass `--sources` with raw `dataset` labels to use
only those rows; documents and questions are split evenly across the listed sources
and the suite records them (`"sources"`), which `audit_suite` enforces. Omitting
`--sources` reproduces earlier suites exactly.

```bash
uv run python scripts/build_suite.py \
  --experiments cloud_financial_small_v1 cloud_financial_medium_v1 cloud_financial_large_v1 \
  --parquet-dir data/financial-english-source-corpus/raw \
  --output-dir llm_flow_evaluation/suites/financial_union_v2 \
  --documents 1000 --questions 500 --scan-rows 2400000 --sources 10k bloomberg_financial_news
```

### Evaluating on another machine (e.g. GH200)

Experiments record absolute paths from the machine that trained them. Set
`LLM_FLOW_SOURCE_ROOT` to that recorded checkout root (for these experiments
`/home/stu5/s0/acp7795/Documents/llm_flow`) and the registry and definition are read
with those paths mapped onto the current checkout. Files are not rewritten, so
fingerprints still match; registry writes (train/select/register/prune) are refused
while it is set. Copy `experiments/` (including run weights and `data/sample.json`) and
the raw Parquet shards unchanged; the shard fingerprint must match training.

`--dtype auto` (default) evaluates PEFT models in BF16 on BF16-capable CUDA, while the
P4 run and scratch models use FP32. Use `--dtype float32` to keep the FP32 protocol;
TF32 matmuls are then disabled (also set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0` in NGC
containers). `scripts/run_eval_fix.sh` wraps prefetching (`prefetch`), the financial
suite (`suite`), and evaluation of all three tiers on one or two GPUs (`eval`);
`requirements-eval.txt` pins the P4 evaluation environment except platform-specific
packages.

The union audit is repeated and snapshotted into each evaluation. Neither training
data nor the original suite is replaced. For future sampling, bootstrap suites
under `llm_flow_evaluation/suites/` are automatically included in preparation
exclusions. Never tune recipes or choose checkpoints using frozen test scores.

The dashboard requires matching suite and scoring-protocol identifiers for direct
multi-evaluation pooling. Incompatible reports show a warning and require an
explicit compatible group. Unversioned legacy exports cannot establish protocol
compatibility across tests. Matching suites do not remove training-budget,
precision, context, or architecture confounders.

## Portable training evidence and best/final weights

Every new evaluation exports `results/training_summary.json`: measured training
tokens/optimizer steps, configured effective batch/LR/LoRA rank, sample hash,
packed-token denominator (raw HDF5 tokens for scratch), token-equivalent epochs,
baseline/final validation metrics, selected checkpoint path/step/reason/protocol,
measured selected-checkpoint exposure, and loss curves. Total training exposure
and exposure at the selected checkpoint are separate. Token-equivalent epochs
count repeated input exposure, not unique corpus coverage.

Missing artifacts yield null fields plus `missing_fields` and warnings; counts
are never inferred from configured budgets. Resumed PEFT runtimes are not assumed
cumulative; unsupported cumulative throughput stays unavailable. The dashboard
prefers the snapshot over live run paths, allowing teammates to view costs/curves
without weights or the original server. Older exports fall back to available run
artifacts and may remain incomplete.

New LoRA/scratch training records `checkpoint_selection.json`. Each lower finite
fixed validation loss saves an immutable inference snapshot under
`best/step_<step>_<unique>/`, recording step, loss, protocol, token counts, hashes,
and reason. Initial base/random evaluation is not a candidate; ties keep the
earlier candidate. Scratch final selection uses the same seeded batch protocol
as periodic checks, even if final reporting uses a different batch count. Resume
rejects changed selection protocols. Best means best among recorded validation
checks, not every optimizer step; frozen test scores never participate.

```bash
# Best checkpoint WITHIN each selected attempt:
uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --device auto --context 512 --checkpoint best

# Original behavior and default; works for legacy completed runs:
uv run --extra eval python scripts/experiment.py evaluate financial_medium_v1 \
  --device auto --context 512 --checkpoint final
```

`scripts/evaluate_models.py` also accepts `--checkpoint best|final`. Best requests
fail for missing evidence; there is no guessed best or final fallback. Inference
snapshots do not replace resumable optimizer checkpoints. Rotating checkpoint
cleanup never visits `best/`; prior best snapshots remain for provenance and use
additional disk space. Whole-attempt retention still protects selected and
evaluation-referenced runs. `select-best` chooses BETWEEN attempts using comparable
final validation metrics; it is separate from this within-attempt selection.

## Frozen tests and compatibility

`experiment.py prepare` builds a bootstrap holdout before selecting training
documents. Sample preparation excludes all snapshotted available frozen suites.
It records document-level membership and hashes. Evaluation audits the suite
against every selected run's training and validation hashes again. Exact hashes
do not detect near duplicates, related excerpts, or original base-pretraining
contamination. Do not change a frozen suite after viewing results.

Scratch runs require audited provenance and `model/initial_model.pt`, `model.pt`,
`config.json`, and `tokenizer_spec.json`. PEFT runs require a pinned base revision,
matching adapter configuration/weights, tokenizer, and split manifest. Both need
completion status and the exact experiment sample hash for registry selection.
Legacy HDF5-only scratch runs are not eligible for audited comparisons.

All selected runs must agree on training source ID/revision. Use the same shared
sample for controlled comparisons. Tokenization and initial pretraining still
differ. Source fingerprints for local Parquet use names and sizes, not full raw
corpus content hashes.

Choose a shared context within every model's capacity and sufficient for each
QA prompt plus 48 generated tokens. Experiment scratch recipes use 512-token
contexts; direct small/medium scratch recipes default to 128 and may need
explicit overrides. Overlong prompts fail rather than being silently truncated.
Evaluation is single device, sequential across models; do not use `torchrun`.

## Metrics and interpretation

| Metric | Meaning |
|---|---|
| Bits per byte | Negative rolling log likelihood divided by UTF-8 bytes and ln(2); lower is better |
| QA accuracy | Whole-response reference match with numeric scale normalization; higher is better |
| Seconds | Harness scoring time after model loading/prompt checks |
| Peak allocated GiB | Peak PyTorch CUDA allocation during scoring; null on CPU/MPS |

The generated task asks for the first dollar-denominated amount in a passage.
`$1 million` and `$1,000,000` match; `25` and `25%` do not. Verbose answers can
fail whole-response matching. This is literal extraction and text modeling, not
broad financial reasoning. More questions expand coverage, not task variety.
Generation is greedy without chat templates.

### QA protocol v2

New evaluations use `financial_amount_v2`; existing suites and saved results are
never rewritten. Rerun the usual evaluation command to create a new timestamped
report. No retraining is needed. Legacy notebook exports retain their old protocol.

The Hugging Face adapter passes `max_new_tokens=48` directly to generation,
overriding inherited model defaults such as 2048, with greedy decoding and one
beam/response. Scratch uses the same 48-token limit. Generation stops on a newline
or the model's EOS; overlong prompts fail. The 48-token limit is a maximum, not
a requirement to generate 48 tokens. Context remains a separate setting.

Reports retain `qa_accuracy` unchanged and add:

| Field | Meaning |
|---|---|
| `normalized_amount_accuracy` | Whole-response numerical USD amount match; permits a missing `$`, `USD`, one final period, valid comma grouping, and equivalent scale words |
| `format_compliance` | Response is only a `$`-prefixed amount without sentence punctuation; independent of whether its value is correct |
| `qa_ci95_low/high` | 95% Wilson interval for strict accuracy |
| `normalized_ci95_low/high` | 95% Wilson interval for numerical accuracy |

Numerical matching rejects other currencies, percentages, explanations, malformed
comma grouping, and multiple candidate amounts. It does not search a verbose
response for a convenient correct answer. This metric is for dollar-amount
extraction, not arbitrary reviewed reasoning answers. Strict scoring keeps its
historical normalization rules, including its limitations.

Each configuration's `qa_analysis.json` contains intervals for all three scores
and mutually exclusive outcomes: correct, formatting-only mismatch, empty answer,
ambiguous response (multiple dollar amounts), wrong amount, or malformed response.
Samples retain these fields for inspection in the dashboard.

`improvement.json` adds `qa_paired`: adapted-minus-baseline changes for all three
scores, improved/regressed/unchanged-correct/unchanged-wrong counts, and 95% paired
question-bootstrap intervals (10,000 resamples, seed 42). Question IDs, documents,
and references must match exactly. Intervals describe uncertainty within this
suite; correlated passages can make them optimistic. They do not establish broad
financial competence or account for training-seed variability. Zero observed
flips can produce a zero-width bootstrap interval even with limited evidence.

`evaluation_config.json` records protocol, effective decoding policy, uncertainty
method, and source hashes. Supporting evaluator modules are copied alongside the
existing evaluator snapshot. Dashboard Overview lets you select strict accuracy,
normalized accuracy, or format compliance, labels zero scores, and shows accuracy
intervals. Adaptation impact shows paired intervals/counts and error categories.
Legacy exports remain readable without invented v2 scores. Cross-evaluation views
keep artifact scores separate and do not invent pooled confidence intervals.

Scratch baseline = random initialization; adapted = scratch-trained weights.
PEFT baseline = pretrained base; adapted = base plus adapter. These changes have
different meanings. Compare final scores across systems separately from
within-model changes. Report actual model IDs, training exposure, precision,
and hardware. Raw per-token perplexities across different tokenizers are not
directly comparable. BPB normalizes by bytes but tokenizers still affect context
windows. Evaluation time/memory are not controlled inference throughput or
training-cost benchmarks.

Local evaluation uses unquantized bases: native BF16 where supported on CUDA,
otherwise FP32; FP32 on
MPS/CPU. Qwen's NF4 training baseline is therefore a different measurement.

Custom reviewed passage-grounded questions use `id`, `document_id`, `context`,
`question`, `answers`, `category`, and `reviewed: true`. Context must match the
saved passage. Review units, calculations, and acceptable answers before
freezing a new suite; the orchestrator does not generate reviewed reasoning tasks.

## UI and dashboard file sources

```bash
uv run --extra eval --extra ui --extra cuda python -m streamlit run ui/app.py
```

On Evaluate, choose an experiment, commit selected completed attempts, and preview
the exact selection. All configured models are required unless Explicit subset
is enabled. Launch the job, refresh its log, then open Financial Results.
The job inherits the environment, so start the UI with evaluation dependencies.

For saved results only:

```bash
uv run --extra ui python -m streamlit run ui/financial_dashboard.py
```

The viewer discovers `experiments/*/evaluations/*/results/comparison.json` and
legacy `llm_flow_evaluation/results/**/comparison.json`. It reads local saved
files and does not download models or sync Drive. No GPU is needed to view them.

| View | Source |
|---|---|
| Evaluation test selector | Discovered comparison folders |
| Overview/headline cards | `comparison.json` summary rows |
| Adaptation impact | Paired summary rows, matching suite and sample counts within each evaluation |
| Answer explorer | `financial_qa` records in `<model>_<mode>/samples.jsonl`; recorded responses and correctness, not rescoring |
| Passage scores | `financial_prose` records in those sample files; log likelihood, UTF-8 bytes, and text |
| Protocol & provenance | `evaluation_config.json`; model/training config, revisions, device, precision, context |
| Training cost | Portable `training_summary.json`; older exports fall back to available run metrics/logs |
| All tests | Separate report rows within a compatible suite/protocol group; no averaging across training sizes or attempts |

`selection.json` beside `results/` is the authoritative orchestration snapshot.
The dashboard's protocol panel uses the evaluator's corresponding model records.
The viewer calculates simple deltas from summary rows and reads recorded paired
intervals/counts from `improvement.json`. CSV downloads use loaded summaries.
It never executes `evaluation_utils.py` snapshots or harness code strings.

Each evaluation's BPB is UTF-8-byte weighted; QA is the fraction of its questions
answered correctly. Time and memory remain per configuration, with missing
memory blank. Cross-size results are separate, not pooled replicates. Paired
changes stay within each original evaluation. Missing samples produce warnings.
New bundles snapshot training logs/counts needed for display; training alone does
not create quality charts.

## Legacy runs and Colab

Existing artifacts and manifests remain untouched. Direct evaluation is still
available for completed legacy runs:

```bash
uv run --extra eval python scripts/evaluate_models.py \
  --runs configs/experiments/evaluation_runs.json \
  --suite llm_flow_evaluation/suites/financial_medium_v1/suite.json \
  --device auto --context 512
```

Legacy suites may be created/audited with `scripts/build_suite.py --runs ...`.
Existing completed runs can be registered in a named experiment only if its
exact sample and model match; registration does not rewrite data provenance.

The [Colab notebook](../notebooks/evaluate_financial_models_colab.ipynb) remains a
separate three-model NVIDIA/Drive workflow with embedded utilities. It does not
support the local scratch adapter. It pins harness 0.4.9/Transformers 4.51.3;
the local stack uses harness 0.4.13 with Transformers 5.x. Record versions and
suite hashes when comparing outputs. Copy Drive results/suites to the matching
legacy local directories to view them; no automatic sync occurs.

## Verification

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

Tests include registry/selection/failure rules, immutable evaluation selections,
UI selection, self-contained synthetic dashboard fixtures, and real tiny CPU
preparation → scratch training → evaluation → dashboard loading. No existing
benchmark outputs are rewritten. Large-scale quality and NVIDIA multi-GPU
performance remain separate experiments.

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
      requirements_freeze.txt
      evaluation_utils.py
      <model>_<baseline-or-adapted>/
        harness_results.json
        samples.jsonl
```

Success prints **Saved evaluation:** and writes `status: complete`. Exceptions
write `status: failed` while preserving snapshots and any partial exports. An
abrupt process kill can leave status running; inspect the log and processes.
A summary appearing in the dashboard alone does not prove a complete comparison.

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

Scratch baseline = random initialization; adapted = scratch-trained weights.
PEFT baseline = pretrained base; adapted = base plus adapter. These changes have
different meanings. Compare final scores across systems separately from
within-model changes. Report actual model IDs, training exposure, precision,
and hardware. Raw per-token perplexities across different tokenizers are not
directly comparable. BPB normalizes by bytes but tokenizers still affect context
windows. Evaluation time/memory are not controlled inference throughput or
training-cost benchmarks.

Local evaluation uses unquantized bases: native BF16 or FP16 on CUDA, FP32 on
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
| All tests | Loaded summaries/samples pooled across evaluations, keeping model IDs and dtypes separate |

`selection.json` beside `results/` is the authoritative orchestration snapshot.
The dashboard's protocol panel uses the evaluator's corresponding model records.
The viewer calculates deltas itself rather than reading `improvement.json`, and
builds CSV downloads from loaded summaries rather than reading `comparison.csv`.
It never executes `evaluation_utils.py` snapshots or harness code strings.

Pooled QA is question-count weighted; BPB is UTF-8-byte weighted. Time is summed,
memory is the maximum available allocation, and missing memory stays blank.
Repeated questions count again. Mixed suites/checkpoints are exploratory;
paired changes stay within each original evaluation. Missing samples produce
warnings and can make pooled BPB unavailable. Training logs/token counts remain
in attempt folders; training alone does not create quality charts.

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

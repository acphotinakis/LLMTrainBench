# Shared financial evaluation

The local Python workflow evaluates completed scratch models and Hugging Face
PEFT adapters on the same frozen passages and questions. Training, evaluation,
and viewing results are separate steps. The website reads saved files on your
computer; the results viewer does not download models or contact Google Drive.

## Local workflow

Run commands from the repository root. Follow [local training](LOCAL_TRAINING.md)
first to prepare shared data and save completed model runs.

1. Select exact run directories in a JSON manifest. Use
   `configs/experiments/evaluation_runs.json` for the recorded local experiments, or copy
   `configs/experiments/evaluation_runs.example.json` and replace its placeholders.
   Omit models that have not completed training. The CLI does not automatically
   select the latest run.
2. Build or verify a frozen suite using that manifest.
3. Evaluate those same runs against the suite.
4. Open Financial Results and select the new evaluation folder.

```bash
uv run python scripts/build_suite.py \
  --runs configs/experiments/evaluation_runs.json \
  --output-dir llm_flow_evaluation/suites/financial_local_v1 \
  --documents 20 --questions 20

uv run --extra eval python scripts/evaluate_models.py \
  --runs configs/experiments/evaluation_runs.json \
  --suite llm_flow_evaluation/suites/financial_local_v1/suite.json \
  --device auto --context 512
```

The builder uses the raw Parquet directory recorded by local training and checks
its shard-name/size fingerprint. `--parquet-dir PATH` selects that directory
explicitly. For Hub-backed runs it can stream their pinned dataset revision.
`--source-jsonl PATH` instead accepts an existing raw corpus export whose records
contain `source`; the caller must ensure its source revision is correct. Do not
use only the sampled training documents as evaluation candidates.

The builder excludes normalized document hashes from every selected training and
validation split. Existing suites are hash-verified and overlap-audited, never
overwritten. Use a new suite directory for changed content or counts. When adding
models to a comparison, rerun this audit with the expanded manifest before scoring.
If a selected run overlaps the existing suite, create a new shared suite and
reevaluate all selected models. Exact hashes do not detect near duplicates,
related excerpts, or contamination from a base model's original pretraining.

## Required training artifacts

PEFT runs require `run_config.json`, `split_manifest.json`, and an `adapter/`
folder containing `adapter_config.json`, `adapter_model.safetensors`, and
`tokenizer_config.json`. Base-model revisions and adapter/base compatibility are
checked. The current loader requires the recorded 32,768-character document cap.

Scratch runs require audited shared-data provenance, train/eval document
manifests, and these files under `model/`:

```text
initial_model.pt
model.pt
config.json
tokenizer_spec.json
```

Train scratch models with the prepared HDF5 data and matching `--data-sample` to
record this provenance. Legacy HDF5-only runs without document provenance are
not eligible for the audited evaluator. Selected runs must agree on their
training source ID and revision. Evaluation separately checks suite overlap.

The evaluator includes a custom scratch harness adapter. Scratch `baseline`
means random initialization and `adapted` means trained weights. For PEFT runs,
`baseline` means the pretrained base and `adapted` means base plus trained adapter.
These baselines answer different questions; compare final scores across models
and interpret within-model changes with that distinction in mind.

## Launch evaluation through the UI

```bash
uv run --extra eval --extra ui python -m streamlit run ui/app.py
```

Open **Evaluate**. Select exact completed runs, a frozen suite, the device, and a
shared context length. The page discovers runs under `runs/` and paths in
`configs/experiments/evaluation_runs.json`; it validates their artifacts. It discovers
suite candidates under `llm_flow_evaluation/suites/`. On launch it verifies the
freeze hash and overlap audit, saves the chosen paths to a timestamped manifest
under `logs/ui_jobs/`, and starts the same Python evaluator as a background job.
It does not build a suite or train models.

Use **Refresh status** to update the log and **Stop evaluation** to terminate the
job. Successful execution ends with `Saved evaluation:`. An ended process without
that marker may have partial results; inspect the log. Context and model
compatibility failures also appear there. The page blocks launch while another
registered GPU job or financial evaluation is running. Install both extras when
starting this control panel so its subprocess inherits the evaluation packages.

## Metrics and protocol

| Metric | Interpretation |
|---|---|
| Bits per byte | Negative rolling log likelihood divided by UTF-8 bytes and ln(2); lower is better |
| QA accuracy | Whole-response match with numeric scale normalization; higher is better |
| Evaluation seconds | Harness scoring time after loading and prompt-length checks |
| Peak allocated GiB | Peak PyTorch CUDA allocation during scoring; unavailable on CPU/MPS |

The generated pilot asks for the first dollar-denominated amount in a passage.
`$1 million` and `$1,000,000` match; `25` and `25%` do not. Verbose explanations
can fail whole-response matching. This measures literal extraction and response
formatting, not broad financial reasoning. Generation is greedy without a chat
template. Larger passage/question counts do not automatically add reasoning tasks.

Use a common context no larger than any selected model's capacity and sufficient
for each QA prompt plus 48 generated tokens. The CLI defaults to 1,024; the UI and
example above use 512. Overlong prompts fail instead of being silently truncated.
Different tokenizers affect rolling windows even on identical text. Per-token
perplexities across different tokenizers are not directly comparable.

Local evaluation uses unquantized models, CUDA BF16 when natively supported or
FP16 otherwise, and FP32 on CPU/MPS. Qwen's evaluation therefore differs from its
NF4 training baseline. Record actual model IDs and precisions: the current Qwen
notebook selects 1.5B, while older local runs may use 0.5B. Evaluation time and
memory are not training cost or controlled inference-throughput measurements.

Custom suites can include manually reviewed passage-grounded questions using
`id`, `document_id`, `context`, `question`, `answers`, `category`, and
`reviewed: true`. Context must equal the saved passage. Review calculations,
units, and acceptable answers before freezing; do not edit tests after scoring.

## Saved results and data flow

```text
runs/<model>/run_<timestamp>/             model weights, adapters, manifests
                     +
llm_flow_evaluation/suites/<suite>/       suite.json and freeze.json
                     |
       scripts/evaluate_models.py
                     |
llm_flow_evaluation/results/run_<timestamp>/
  evaluation_config.json
  comparison.json
  comparison.csv
  improvement.json
  requirements_freeze.txt
  evaluation_utils.py
  <label>_baseline/
    harness_results.json
    samples.jsonl
  <label>_adapted/
    harness_results.json
    samples.jsonl
```

The local evaluator defaults to `llm_flow_evaluation/results`; overriding
`--output-root` elsewhere makes results invisible to the default viewer unless
copied into its search tree. Scores and samples are written after each completed
model/mode, so later failures can leave partial comparisons. Local package/source
snapshots are written before scoring. Keep the frozen suite with the results.
Sample files contain corpus passages and answers.

## Local results dashboard

For viewing saved results only:

```bash
uv run --extra ui python -m streamlit run ui/financial_dashboard.py
```

Open the printed browser URL, normally `http://localhost:8501`. For launching
jobs as well, use the full control-panel command with **both** extras above.
Its **Financial Results** page opens the same viewer. No GPU is required to view
saved results; evaluation may need to download the selected base model.

`ui/financial_dashboard.py` renders the views; `ui/financial_results.py` loads and
aggregates their saved data:

| UI view | Files read and calculations |
|---|---|
| Evaluation test selector | Recursively discovers `comparison.json` under `llm_flow_evaluation/results/` on each rerun |
| Overview and headline cards | `comparison.json`: QA, BPB, duration, CUDA memory, counts, model ID, precision |
| Adaptation impact | Pairs baseline/adapted rows from `comparison.json` within each test, requiring matching suite hashes and sample counts |
| Answer explorer | `<label>_<mode>/samples.jsonl`: `financial_qa` records with questions, accepted answers, saved responses, and recorded correctness; answers are not rescored |
| Passage scores | The same sample files' `financial_prose` records: passage text, log likelihood, byte count, and derived passage BPB |
| Protocol & provenance | `evaluation_config.json`: selected runs, training configurations, revisions, available artifact hashes, device, precision, and context |
| All tests | Summary rows and sample files across discovered tests; QA is question-count weighted and BPB is UTF-8-byte weighted |

The viewer computes paired deltas itself; it does not read `improvement.json`.
It generates filtered CSV downloads from loaded data rather than reading
`comparison.csv`. `harness_results.json` preserves full raw harness output;
`requirements_freeze.txt` and `evaluation_utils.py` are reproducibility snapshots,
not executed by the viewer. Training logs and token counts stay in model run
folders and are not the source of the quality charts.

**All tests** keeps model IDs and dtypes separate, sums evaluation time, and takes
the maximum available CUDA allocation. Missing memory stays blank. Repeated
questions count again; mixed-suite or mixed-checkpoint pooling is exploratory.
Paired changes stay within original tests. Missing samples produce warnings and
can make pooled BPB unavailable. A visible summary does not establish a completed
four-model evaluation. Check the job log and expected baseline/adapted rows.

## Colab alternative

[The Colab evaluation notebook](../notebooks/evaluate_financial_models_colab.ipynb)
is a separate, self-contained NVIDIA/Drive workflow. It selects the latest complete
Qwen, SmolLM2, and Pythia runs from its configured Drive roots unless `RUN_DIRS`
is set explicitly. Its embedded evaluator does not include the local scratch
adapter; use the Python workflow for scratch comparisons.

The notebook pins harness 0.4.9 and Transformers 4.51.3. The local evaluation extra
pins harness 0.4.13 for the project's Transformers 5.x stack. Do not assume their
embedded implementations or environments are identical. Record versions, suite
hashes, model IDs, and evaluation settings when comparing outputs.

Colab suites and results live under `MyDrive/llm_flow_evaluation/`, with result
folders named `<suite>_<timestamp>`. Download suites and result folders into the
corresponding local `llm_flow_evaluation/suites/` and `results/` directories to
inspect them locally. The dashboard does not sync Google Drive automatically.

## Validation

```bash
uv run --extra eval --extra ui python -m unittest discover -s tests
```

Tests cover suite integrity/exclusions, run validation, answer scoring, byte
weighting, real tiny CPU scratch/PEFT harness runs, and dashboard/launcher behavior.
They do not establish production-scale model quality or validate multi-GPU
hardware. See [local training](LOCAL_TRAINING.md) for training setup and limitations.

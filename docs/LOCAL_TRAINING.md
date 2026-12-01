# Local financial training and evaluation

The local workflow uses PyTorch and PEFT. Apple MPS and CPU use unquantized FP32
LoRA. CUDA uses BF16 when natively supported, otherwise FP16; its default is NF4
QLoRA, with `--quantization none` available for ordinary LoRA. MLX and TRL are not
required. PEFT adapter exports can be loaded by the shared Hugging Face evaluator.

## Install

```bash
uv sync
```

For local evaluation and optional UI tools:

```bash
uv sync --extra eval --extra ui
```

On a Linux CUDA machine, use `uv sync --extra cuda` for bitsandbytes. Distributed
CUDA jobs can use `torchrun`; CPU/MPS training is single process. CUDA and DDP
paths require validation on NVIDIA hardware, which was not available locally.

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

"""Financial experiment pages backed by the current local CLI tools."""
import shlex
import sys
from pathlib import Path

import streamlit as st

from ui import jobs

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"Small": ("3k", 3000, 30000), "Medium": ("30k", 30000, 300000), "Large": ("300k", 300000, 2300000)}
MODELS = {
    "Qwen2.5-1.5B": "configs/experiments/medium/qwen25_15b.json",
    "Pythia-410M": "configs/experiments/medium/pythia_410m.json",
    "SmolLM2-360M": "configs/experiments/medium/smollm2_360m.json",
    "Qwen2.5-0.5B": "configs/experiments/medium/qwen25_05b.json",
}


def job_controls(key, args, kind="cpu", ready=True):
    argv = [sys.executable, "-u", *args]
    st.code(shlex.join(argv), language="bash")
    status = jobs.status(key)
    busy = jobs.gpu_busy()
    st.write("Status:", status)
    blocked = status == "running" or (kind == "gpu" and busy is not None)
    if st.button("Start", key=f"start_{key}", disabled=blocked or not ready):
        try:
            jobs.launch(key, argv, kind=kind)
            st.rerun()
        except OSError as error:
            st.error(str(error))
    if st.button("Stop", key=f"stop_{key}", disabled=status != "running"):
        jobs.stop(key)
        st.rerun()
    st.button("Refresh status", key=f"refresh_{key}")
    st.code(jobs.tail_log(key) or "No log yet.", language="text")


def home():
    st.title("Financial model experiments")
    st.write("Freeze a test suite → prepare shared data → train models → evaluate → inspect results.")
    st.write("Use the sidebar to train your own transformer and adapt Qwen, Pythia, or SmolLM2 on the same financial documents.")
    st.caption("Apple MPS, NVIDIA CUDA, and CPU are selected by the training scripts. Each run saves its own artifacts.")
    st.subheader("Jobs")
    for job in jobs.active_jobs():
        st.write(job["job_id"], jobs.status(job["job_id"]))
    st.caption("Guides: docs/LOCAL_TRAINING.md and docs/FINANCIAL_EVALUATION.md")


def data():
    st.title("Financial data")
    st.caption("Freeze the held-out test before preparing training data. Keep frozen suites when clearing runs.")
    task = st.radio("Task", ["Freeze evaluation suite", "Prepare training sample"])
    size = st.selectbox("Size", list(SIZES))
    tag, count, scan = SIZES[size]
    if task == "Freeze evaluation suite":
        existing = st.checkbox("Exclude existing training runs")
        manifest = st.text_input("Run manifest", "configs/experiments/evaluation_runs.json") if existing else None
        folder = st.text_input("Suite directory", f"llm_flow_evaluation/suites/financial_{size.lower()}_v1")
        docs, questions, budget = {"Small": (20, 20, 100000), "Medium": (200, 100, 300000), "Large": (1000, 500, 1000000)}[size]
        args = ["scripts/build_suite.py", "--output-dir", folder, "--documents", str(docs), "--questions", str(questions), "--scan-rows", str(budget)]
        if existing:
            args += ["--runs", manifest]
        else:
            st.info("Bootstrap does not audit existing training runs. Use exclusion mode if models already exist.")
            args += ["--bootstrap", "--parquet-dir", "data/financial-english-source-corpus/raw"]
        job_controls("financial_suite", args)
    else:
        sample = st.text_input("Shared sample", f"data/shared/financial_sample_{tag}_v1.json")
        args = ["scripts/prepare_data.py", "--sample", sample, "--sample-docs", str(count), "--max-scanned-rows", str(scan), "--shuffle-buffer", "10000", "--hdf5-dir", str(Path(sample).with_suffix("") / "hdf5")]
        job_controls("financial_data", args)


def train(scratch=False):
    st.title("Train from scratch" if scratch else "Fine-tune models")
    st.caption("Start with a two-step smoke test to verify the pipeline. It does not establish model quality.")
    sample = st.text_input("Shared sample", "data/shared/financial_sample_3k_v1.json")
    device = st.selectbox("Device", ["auto", "mps", "cuda", "cpu"])
    smoke = st.checkbox("Two-step smoke test", value=True)
    steps = 2 if smoke else int(st.number_input("Optimizer steps", min_value=1, value=100))
    batch = int(st.number_input("Microbatch size", min_value=1, value=1))
    if scratch:
        preset = st.selectbox("Model preset", ["tiny", "77m", "student", "small"])
        hdf5 = Path(sample).with_suffix("") / "hdf5"
        args = ["scripts/train_scratch.py", "--preset", preset, "--arch", "modern", "--device", device, "--train-path", str(hdf5 / "train.h5"), "--dev-path", str(hdf5 / "val.h5"), "--data-sample", sample, "--steps", str(steps), "--batch-size", str(batch), "--sample", ""]
        if smoke:
            args += ["--eval-every", "2", "--checkpoint-every", "1", "--final-eval-iters", "2", "--set", "t_eval_iters=2"]
        st.caption("Tiny has a 128-token context; use a compatible shared evaluation context. Other presets can require much more memory.")
        key = "financial_scratch"
        ready = all((ROOT / p).is_file() for p in [sample, str(hdf5 / "train.h5"), str(hdf5 / "val.h5")])
    else:
        model = st.selectbox("Base model", list(MODELS))
        accum = int(st.number_input("Gradient accumulation", min_value=1, value=8))
        args = ["scripts/finetune_lora.py", "--config", MODELS[model], "--sample", sample, "--device", device, "--max-steps", str(steps), "--batch-size", str(batch), "--grad-accum", str(accum)]
        if smoke:
            args += ["--eval-every", "2", "--save-every", "1", "--eval-blocks", "2"]
        key = "financial_finetune"
        ready = (ROOT / sample).is_file()
    if not ready:
        st.warning("Prepare the selected shared sample and matching HDF5 files before training.")
    job_controls(key, args, kind="cpu" if device == "cpu" else "gpu", ready=ready)

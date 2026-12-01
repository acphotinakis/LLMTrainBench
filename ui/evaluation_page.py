"""Select saved experiments and launch the shared financial evaluator."""

import importlib.util
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from src.financial_eval import audit_suite, load_runs, suite_digest
from src.run_artifacts import write_json
from ui import jobs, theme

ROOT = Path(__file__).resolve().parents[1]
JOB = "financial_evaluation"


def discover_runs():
    candidates = set((ROOT / "runs").glob("*/run_*"))
    manifest = ROOT / "configs/experiments/evaluation_runs.json"
    if manifest.is_file():
        candidates.update(ROOT / p for p in json.loads(manifest.read_text()).values())
    available = {}
    for path in sorted(candidates):
        try:
            status = path / "run_status.json"
            if status.exists() and json.loads(status.read_text()).get("status") != "complete":
                continue
            label = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{path.parent.name}_{path.name}")
            if label in available:
                label += f"_{len(available) + 1}"
            load_runs({label: str(path)})
            available[label] = str(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return available


def discover_suites():
    return sorted((ROOT / "llm_flow_evaluation/suites").glob("*/suite.json"))


def launch_evaluation(selected, suite_path, device, context):
    if importlib.util.find_spec("lm_eval") is None:
        raise ValueError("Install evaluation dependencies and restart: uv sync --extra eval --extra ui")
    if jobs.status(JOB) == "running" or jobs.gpu_busy() is not None:
        raise ValueError("Another evaluation or GPU job is running. Stop it before launching.")
    _, excluded = load_runs(selected)
    suite_path = Path(suite_path)
    suite = json.loads(suite_path.read_text())
    freeze = json.loads((suite_path.parent / "freeze.json").read_text())
    if suite_digest(suite) != freeze["suite_sha256"]:
        raise ValueError("Frozen evaluation suite was modified.")
    audit_suite(suite, excluded)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    manifest = ROOT / "logs/ui_jobs/manifests" / f"financial_runs_{stamp}.json"
    write_json(manifest, selected)
    argv = [sys.executable, "-u", str(ROOT / "scripts/evaluate_models.py"),
            "--runs", str(manifest), "--suite", str(suite_path.resolve()),
            "--device", device, "--context", str(context),
            "--output-root", str(ROOT / "llm_flow_evaluation/results")]
    return jobs.launch(JOB, argv, kind="cpu" if device == "cpu" else "gpu")


def main():
    theme.setup_page("Financial evaluation", "📊")
    theme.hero("📊 Financial evaluation", "Compare saved scratch models and pretrained-model adapters on one frozen suite.")
    available = discover_runs()
    suites = discover_suites()
    st.caption("Each option identifies an exact saved run. Scratch baselines use random initialization; adapter baselines use the pretrained model.")
    selected = st.multiselect("Completed runs", list(available), default=list(available),
                             format_func=lambda key: available[key], key="financial_runs")
    if not available:
        st.warning("No complete financial runs found under runs/ or the local evaluation manifest.")
    suite = st.selectbox("Frozen suite", suites, format_func=str, key="financial_suite")
    if not suites:
        st.info("Build a suite with scripts/build_suite.py before evaluating.")
    device = st.selectbox("Device", ["auto", "mps", "cuda", "cpu"])
    context = int(st.number_input("Shared context length", min_value=64, value=512, step=64))
    status = jobs.status(JOB)
    busy = jobs.gpu_busy()
    st.write("Job status:", status)
    if busy and busy != JOB:
        st.warning(f"GPU job {busy} is running.")
    if st.button("Run financial evaluation", key="launch_financial", type="primary",
                 disabled=not selected or suite is None or status == "running" or busy is not None):
        try:
            launch_evaluation({key: available[key] for key in selected}, suite, device, context)
            st.success("Evaluation started. Refresh status to follow progress.")
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            st.error(str(error))
    if st.button("Stop evaluation", disabled=status != "running"):
        jobs.stop(JOB)
        st.rerun()
    st.button("Refresh status")
    log = jobs.tail_log(JOB)
    st.code(log or "No evaluation log yet.", language="text")
    if status == "finished" and "Saved evaluation:" not in log:
        st.warning("Process ended without a completion marker. Inspect the log; results may be partial.")
    st.caption("Successful runs end with 'Saved evaluation:'. Open Financial Results to view the saved comparisons. Context/compatibility failures are reported in the job log.")

"""Experiment-first controls: one definition, explicit model attempts."""

import streamlit as st

from src.experiments import MODELS, ROOT, Experiment
from ui import jobs
from ui.workflow import job_controls


def experiment_picker(key):
    names = sorted(p.parent.name for p in (ROOT / "experiments").glob("*/experiment.json"))
    if not names:
        st.info("Create a named experiment on Home first. Existing legacy results remain available in Financial Results.")
        return None
    name = st.selectbox("Experiment", names, key="active_experiment")
    return Experiment(name)


def home():
    st.title("Financial model experiments")
    st.write("Create an experiment → prepare its suite and data → train attempts → select completed attempts → evaluate.")
    with st.expander("Create experiment", expanded=True):
        name = st.text_input("Experiment name", "financial_medium_v1")
        size = st.selectbox("Recipe size", ["small", "medium", "large"], index=1)
        models = st.multiselect("Models", list(MODELS), default=["scratch", "qwen", "pythia", "smollm2"])
        if st.button("Create experiment", key="create_experiment"):
            try:
                Experiment(name).create(size, models)
                st.success(f"Created {name}. Open Data to prepare it.")
            except (OSError, ValueError) as error:
                st.error(str(error))
    experiment = experiment_picker("home")
    if experiment:
        st.json(experiment.registry())
    st.subheader("Jobs")
    for job in jobs.active_jobs():
        st.write(job["job_id"], jobs.status(job["job_id"]))


def data():
    st.title("Experiment data")
    experiment = experiment_picker("data")
    if not experiment:
        return
    st.write("Prepare the frozen holdout first, then shared train/validation data and HDF5. Existing samples and suites are verified, never silently replaced.")
    definition = experiment.definition()
    st.json({"suite": definition["suite"], "data": definition["data"]})
    job_controls(f"prepare_{experiment.name}", ["scripts/experiment.py", "prepare", experiment.name])


def train(scratch=False):
    st.title("Train from scratch" if scratch else "Fine-tune models")
    experiment = experiment_picker("scratch" if scratch else "finetune")
    if not experiment:
        return
    models = [m for m in experiment.definition()["models"] if (m == "scratch") == scratch]
    if not models:
        st.info("This experiment has no models for this page.")
        return
    model = st.selectbox("Model", models)
    device = st.selectbox("Device", ["auto", "mps", "cuda", "cpu"])
    smoke = st.checkbox("Two-step smoke test", value=True)
    override = smoke or st.checkbox("Override configured training budget", value=False)
    steps = 2 if smoke else int(st.number_input("Optimizer steps", min_value=1, value=100)) if override else None
    batch = int(st.number_input("Microbatch size", min_value=1, value=1))
    accum = int(st.number_input("Gradient accumulation", min_value=1, value=8 if not scratch else 1))
    nproc = int(st.number_input("Processes (CUDA or CPU distributed only)", min_value=1, value=1))
    args = ["scripts/experiment.py", "train", experiment.name, "--model", model,
            "--device", device, "--batch-size", str(batch), "--grad-accum", str(accum), "--nproc", str(nproc)]
    if steps is not None:
        args += ["--steps", str(steps)]
    st.caption("Each launch creates a separate attempt. Only the first success is selected automatically; change selections on Evaluate. Smoke tests verify execution, not quality.")
    ready = (experiment.path / "prepared.json").is_file()
    if not ready:
        st.warning("Prepare this experiment on Data before training.")
    job_controls(f"train_{experiment.name}_{model}", args, "cpu" if device == "cpu" else "gpu", ready)


def evaluate():
    st.title("Evaluate experiment")
    experiment = experiment_picker("evaluate")
    if not experiment:
        return
    registry = experiment.registry()
    st.caption("Choose attempts explicitly. New successful attempts do not replace existing selections. Test scores never determine the selection.")
    for model, attempts in registry["runs"].items():
        completed = [key for key, value in attempts.items() if value["status"] == "complete"]
        selected = registry["selected_runs"].get(model)
        with st.expander(f"{model} · selected: {selected or 'none'}"):
            st.json(attempts)
            ranking = experiment.rank_runs(model)
            rows = [{"protocol": protocol, "rank": index + 1, "attempt": row["attempt"], "validation_loss": row["loss"]}
                    for protocol, group in ranking["groups"].items() for index, row in enumerate(group)]
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")
                protocols = list(ranking["groups"])
                protocol = st.selectbox("Validation protocol", protocols,
                                        index=0 if len(protocols) == 1 else None,
                                        key=f"protocol_{experiment.name}_{model}")
                if protocol:
                    st.json(ranking["groups"][protocol][0]["settings"])
                if st.button("Select best validation run", disabled=protocol is None,
                             key=f"best_{experiment.name}_{model}"):
                    try:
                        best = experiment.select_best(model, protocol)
                        st.session_state[f"attempt_{experiment.name}_{model}"] = best
                        st.rerun()
                    except (OSError, ValueError, KeyError) as error:
                        st.error(str(error))
            if ranking["unranked"]:
                st.caption("Runs without comparable, finite validation metrics are preserved and not ranked.")
                st.json(ranking["unranked"])
            if completed:
                attempt_key = f"attempt_{experiment.name}_{model}"
                index = None if attempt_key in st.session_state else completed.index(selected) if selected in completed else 0
                attempt = st.selectbox("Attempt", completed, index=index, key=attempt_key)
                if st.button("Select attempt", key=f"select_{experiment.name}_{model}"):
                    try:
                        experiment.select(model, attempt)
                        st.rerun()
                    except (OSError, ValueError, KeyError) as error:
                        st.error(str(error))
            keep = st.selectbox("Retain top validation runs per protocol", [3, 4, 5],
                                key=f"keep_{experiment.name}_{model}")
            preview_key = f"prune_preview_{experiment.name}_{model}"
            if st.button("Preview cleanup", key=f"preview_{experiment.name}_{model}"):
                try:
                    st.session_state[preview_key] = experiment.prune(model, keep)
                except (OSError, ValueError, KeyError) as error:
                    st.error(str(error))
            plan = st.session_state.get(preview_key)
            if plan:
                st.json(plan)
                st.caption("Cleanup deletes the listed run artifacts, preserving registry tombstones. Selected, evaluation-referenced, external, running, and unranked runs are preserved.")
                if st.button("Delete listed run artifacts", disabled=not plan["delete"],
                             key=f"apply_prune_{experiment.name}_{model}"):
                    try:
                        experiment.prune(model, keep, apply=True, plan_id=plan["plan_id"])
                        del st.session_state[preview_key]
                        st.rerun()
                    except (OSError, ValueError, KeyError) as error:
                        st.error(str(error))
    subset = st.checkbox("Evaluate an explicit subset", value=False)
    models = st.multiselect("Models to evaluate", list(registry["runs"]), default=list(registry["runs"]), disabled=not subset)
    if not subset:
        models = list(registry["runs"])
    ready = True
    try:
        selections = experiment.selections(models)
        st.write("Exact evaluation selection:")
        st.json(selections)
    except (OSError, ValueError, KeyError) as error:
        st.warning(str(error))
        ready = False
    device = st.selectbox("Device", ["auto", "mps", "cuda", "cpu"])
    context = int(st.number_input("Shared context length", min_value=64, value=512, step=64))
    checkpoint = st.selectbox('Checkpoint weights', ['final', 'best'])
    st.caption('Best means the lowest recorded fixed validation loss within each attempt; older runs may have final weights only.')
    args = ["scripts/experiment.py", "evaluate", experiment.name, "--device", device, "--context", str(context)]
    args += ['--checkpoint', checkpoint]
    if subset:
        args += ["--models", *models]
    job_controls("financial_evaluation", args, "cpu" if device == "cpu" else "gpu", ready)
    st.caption("Success ends with 'Saved evaluation:'. Selection and suite snapshots are saved beside results. Open Financial Results to inspect this evaluation.")

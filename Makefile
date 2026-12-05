BATCH_DIR ?=
EXPERIMENT_PREFIX ?= financial
CONTEXT ?= 512
DEVICE ?= cuda
ifeq ($(strip $(BATCH_DIR)),)
UV_EVAL := uv run --extra cuda --extra eval --extra ui python scripts/experiment.py
EVAL_ARGS = evaluate "$(EXPERIMENT_PREFIX)_$(1)_v1"
else
UV_EVAL := uv run --extra cuda --extra eval --extra ui python scripts/evaluate_models.py
EVAL_ARGS = --runs "$(BATCH_DIR)/$(1)/evaluation_runs.json" --suite "llm_flow_evaluation/suites/financial_$(1)_v1/suite.json"
endif

.PHONY: help eval-seq eval-parallel eval-small eval-medium eval-large dashboard

help:
	@echo "Targets:"
	@echo "  make eval-seq       Run small, medium, large evaluations sequentially"
	@echo "  make eval-parallel  Run small, medium, large evaluations in parallel on GPUs 0, 1, 2"
	@echo "  make eval-small     Evaluate small suite only"
	@echo "  make eval-medium    Evaluate medium suite only"
	@echo "  make eval-large     Evaluate large suite only"
	@echo "  make dashboard      Launch the Streamlit results dashboard"
	@echo ""
	@echo "Variables (override as needed):"
	@echo "  EXPERIMENT_PREFIX=$(EXPERIMENT_PREFIX) (named experiments by default)"
	@echo "  BATCH_DIR=$(BATCH_DIR) (set only for legacy runs/batch_* outputs)"
	@echo "  CONTEXT=$(CONTEXT)"
	@echo "  DEVICE=$(DEVICE)"

eval-small:
	$(UV_EVAL) \
		$(call EVAL_ARGS,small) \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-medium:
	$(UV_EVAL) \
		$(call EVAL_ARGS,medium) \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-large:
	$(UV_EVAL) \
		$(call EVAL_ARGS,large) \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-seq:
	for size in small medium large; do \
		$(UV_EVAL) \
			$(call EVAL_ARGS,$$size) \
			--context $(CONTEXT) \
			--device $(DEVICE) || exit $$?; \
	done

eval-parallel:
	CUDA_VISIBLE_DEVICES=0 $(UV_EVAL) $(call EVAL_ARGS,small) --context $(CONTEXT) --device $(DEVICE) & p1=$$!; \
	CUDA_VISIBLE_DEVICES=1 $(UV_EVAL) $(call EVAL_ARGS,medium) --context $(CONTEXT) --device $(DEVICE) & p2=$$!; \
	CUDA_VISIBLE_DEVICES=2 $(UV_EVAL) $(call EVAL_ARGS,large) --context $(CONTEXT) --device $(DEVICE) & p3=$$!; \
	status=0; \
	wait $$p1 || status=1; \
	wait $$p2 || status=1; \
	wait $$p3 || status=1; \
	exit $$status

dashboard:
	uv run --extra ui python -m streamlit run ui/financial_dashboard.py

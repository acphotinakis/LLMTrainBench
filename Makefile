BATCH_DIR ?= runs/batch_20261202_000345_3964332
CONTEXT ?= 512
DEVICE ?= cuda
UV_EVAL := uv run --extra cuda --extra eval --extra ui python scripts/evaluate_models.py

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
	@echo "  BATCH_DIR=$(BATCH_DIR)"
	@echo "  CONTEXT=$(CONTEXT)"
	@echo "  DEVICE=$(DEVICE)"

eval-small:
	$(UV_EVAL) \
		--runs "$(BATCH_DIR)/small/evaluation_runs.json" \
		--suite "llm_flow_evaluation/suites/financial_small_v1/suite.json" \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-medium:
	$(UV_EVAL) \
		--runs "$(BATCH_DIR)/medium/evaluation_runs.json" \
		--suite "llm_flow_evaluation/suites/financial_medium_v1/suite.json" \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-large:
	$(UV_EVAL) \
		--runs "$(BATCH_DIR)/large/evaluation_runs.json" \
		--suite "llm_flow_evaluation/suites/financial_large_v1/suite.json" \
		--context $(CONTEXT) \
		--device $(DEVICE)

eval-seq:
	for size in small medium large; do \
		$(UV_EVAL) \
			--runs "$(BATCH_DIR)/$$size/evaluation_runs.json" \
			--suite "llm_flow_evaluation/suites/financial_$${size}_v1/suite.json" \
			--context $(CONTEXT) \
			--device $(DEVICE) || exit $$?; \
	done

eval-parallel:
	CUDA_VISIBLE_DEVICES=0 $(UV_EVAL) --runs "$(BATCH_DIR)/small/evaluation_runs.json" --suite "llm_flow_evaluation/suites/financial_small_v1/suite.json" --context $(CONTEXT) --device $(DEVICE) & p1=$$!; \
	CUDA_VISIBLE_DEVICES=1 $(UV_EVAL) --runs "$(BATCH_DIR)/medium/evaluation_runs.json" --suite "llm_flow_evaluation/suites/financial_medium_v1/suite.json" --context $(CONTEXT) --device $(DEVICE) & p2=$$!; \
	CUDA_VISIBLE_DEVICES=2 $(UV_EVAL) --runs "$(BATCH_DIR)/large/evaluation_runs.json" --suite "llm_flow_evaluation/suites/financial_large_v1/suite.json" --context $(CONTEXT) --device $(DEVICE) & p3=$$!; \
	status=0; \
	wait $$p1 || status=1; \
	wait $$p2 || status=1; \
	wait $$p3 || status=1; \
	exit $$status

dashboard:
	uv run --extra ui python -m streamlit run ui/financial_dashboard.py

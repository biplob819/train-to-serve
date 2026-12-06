# CPU targets for N1.1; N2.1's GPU targets run on Kaggle through notebooks/kaggle/n21_lora_1gpu.ipynb.
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: prep smoke test lint train-1gpu eval-1gpu score-1gpu land
prep:  ## download gretelai/synthetic_text_to_sql, filter, split, hash -> data/processed (network)
	uv run python -m t2s prep --source hf --out data/processed
smoke:  ## CPU smoke on the committed fixture -> tmp/smoke (no network)
	uv run python -m t2s smoke --out tmp/smoke
test:
	$(TEST)
lint:
	uv run ruff check .
N21 = --config configs/train/lora_1gpu.yaml --data data/processed
train-1gpu:  ## N2.1 LoRA run on one GPU (Kaggle; LABEL=run-a|run-b)
	CUDA_VISIBLE_DEVICES=0 python -m t2s train $(N21) --label $(or $(LABEL),run-a) --out tmp/n21/$(or $(LABEL),run-a) --results results/n21 --registry results/n21/registry.sqlite
eval-1gpu:  ## N2.1 held-out generation, four passes (vLLM)
	CUDA_VISIBLE_DEVICES=0 python -m t2s generate $(N21) --results results/n21 --engine vllm --pass base --pass base-chat:chat --pass run-a=tmp/n21/run-a/adapter --pass run-b=tmp/n21/run-b/adapter
score-1gpu:  ## N2.1 scores, promotion rule, repeatability (CPU)
	python -m t2s score $(N21) --results results/n21 --registry results/n21/registry.sqlite
land:  ## N2.1: validate the Kaggle results zip and land it in results/n21 (ZIP=path/to/n21_results.zip [SMOKE=path/to/smoke.json])
	@test -n "$(ZIP)" || { echo "usage: make land ZIP=path/to/n21_results.zip [SMOKE=path/to/smoke.json]"; exit 2; }
	uv run python -m t2s land "$(ZIP)" $(if $(SMOKE),--smoke "$(SMOKE)")

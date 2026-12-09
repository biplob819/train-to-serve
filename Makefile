# CPU targets for N1.1; N2.1's and N3.1's GPU targets run on Kaggle through notebooks/kaggle/ (n21_lora_1gpu, n31_lora_2gpu).
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: prep smoke test lint train-1gpu eval-1gpu score-1gpu land dist-check-2gpu train-2gpu scaling-2gpu land-n31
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
land:  ## N2.1: validate the Kaggle results zip (its smoke report is inside) and land it in results/n21 (ZIP=path/to/n21_results.zip)
	@test -n "$(ZIP)" || { echo "usage: make land ZIP=path/to/n21_results.zip"; exit 2; }
	uv run python -m t2s land "$(ZIP)"
N31 = --config configs/train/lora_2gpu_ddp.yaml
dist-check-2gpu:  ## N3.1: DDP on a tiny model for 2 steps and a timed all-reduce, on both GPUs (Kaggle)
	CUDA_VISIBLE_DEVICES=0,1 python -m t2s launch --nproc 2 -- dist-check $(N31) --out results/n31/dist_check.json
train-2gpu:  ## N3.1: the 2-GPU DDP run (Kaggle; needs the prereg's N3.1 amendment)
	CUDA_VISIBLE_DEVICES=0,1 python -m t2s launch --nproc 2 -- train $(N31) --data data/processed --label run-2gpu --out tmp/n31/run-2gpu --results results/n31 --registry results/n31/registry.sqlite
scaling-2gpu:  ## N3.1: scaling.json from runs/run-2gpu and runs/run-1gpu (the 1-GPU run: make train-1gpu with N3.1's notebook command)
	python -m t2s scaling-report --results results/n31 --config-one configs/train/lora_1gpu.yaml --config-two configs/train/lora_2gpu_ddp.yaml --reference results/n21/runs/run-a
land-n31:  ## N3.1: validate the Kaggle zip and land it in results/n31 (ZIP=path/to/n31_results.zip)
	@test -n "$(ZIP)" || { echo "usage: make land-n31 ZIP=path/to/n31_results.zip"; exit 2; }
	uv run python -m t2s land "$(ZIP)" --node N3.1

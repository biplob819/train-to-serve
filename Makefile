# CPU targets for N1.1; N2.1's, N3.1's, N4.1's and N5.1's GPU targets run on Kaggle through notebooks/kaggle/
# (n21_lora_1gpu, n31_lora_2gpu, n41_lora_vs_qlora, n51_promote_serve).
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts= -p xdist.plugin -n 4 --dist loadfile
.PHONY: prep smoke test lint train-1gpu eval-1gpu score-1gpu land dist-check-2gpu train-2gpu scaling-2gpu land-n31 \
	quant-check-n41 train-lora-n41 train-qlora-n41 eval-n41 method-report-n41 full-fit-n41 land-n41 \
	adapters-n51 corrupt-n51 eval-n51 gate-n51 serve-bench serve-report land-n51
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
N41 = --data data/processed --results results/n41 --registry results/n41/registry.sqlite
quant-check-n41:  ## N4.1: the QLoRA config's 4-bit load and one training pass on the GPU (Kaggle; needs Amendment 2)
	CUDA_VISIBLE_DEVICES=0 python -m t2s quant-check --config configs/train/qlora_1gpu.yaml --out results/n41/quant_check.json
train-lora-n41:  ## N4.1: the LoRA side, N2.1's config under Amendment 2 (Kaggle)
	CUDA_VISIBLE_DEVICES=0 python -m t2s train --config configs/train/lora_1gpu.yaml --prereg n41 $(N41) --label run-lora --out tmp/n41/run-lora
train-qlora-n41:  ## N4.1: the QLoRA run, base in 4-bit (Kaggle)
	CUDA_VISIBLE_DEVICES=0 python -m t2s train --config configs/train/qlora_1gpu.yaml $(N41) --label run-qlora --out tmp/n41/run-qlora
eval-n41:  ## N4.1: three passes in one vLLM engine on the fp16 base
	CUDA_VISIBLE_DEVICES=0 python -m t2s generate --config configs/train/lora_1gpu.yaml --prereg n41 --data data/processed --results results/n41 --engine vllm --pass base --pass run-lora=tmp/n41/run-lora/adapter --pass run-qlora=tmp/n41/run-qlora/adapter
method-report-n41:  ## N4.1: score the three passes and write results/n41/methods.json (CPU)
	python -m t2s method-report --config-lora configs/train/lora_1gpu.yaml --config-qlora configs/train/qlora_1gpu.yaml $(N41)
full-fit-n41:  ## N4.1: the full fine-tune memory-fit probe, Qwen2.5-0.5B on the GPU (Kaggle; needs Amendment 2)
	CUDA_VISIBLE_DEVICES=0 python -m t2s full-fit --config configs/train/fullfit_0p5b.yaml --data data/processed --out results/n41/full_fit.json
land-n41:  ## N4.1: validate the Kaggle zip and land it in results/n41 (ZIP=path/to/n41_results.zip)
	@test -n "$(ZIP)" || { echo "usage: make land-n41 ZIP=path/to/n41_results.zip"; exit 2; }
	uv run python -m t2s land "$(ZIP)" --node N4.1
N51 = --serve-config configs/serve/multilora.yaml
N51_ADAPTERS ?= tmp/n51/adapters
adapters-n51:  ## N5.1: the candidates' adapters from SEARCH (Kaggle: /kaggle/input), sha256 checked (needs Amendment 3)
	python -m t2s adapters-fetch $(N51) --search $(or $(SEARCH),/kaggle/input) --out $(N51_ADAPTERS) --report results/n51/adapters.json
corrupt-n51:  ## N5.1: the deliberately bad adapter from its source adapter (the config's recipe)
	python -m t2s corrupt-adapter $(N51) --adapters $(N51_ADAPTERS) --report results/n51/bad_adapter.json
eval-n51:  ## N5.1: base, the three candidates and the bad adapter in one vLLM engine
	CUDA_VISIBLE_DEVICES=0 python -m t2s generate --config configs/train/lora_1gpu.yaml --prereg n51 --data data/processed --results results/n51 --engine vllm --pass base --pass run-a=$(N51_ADAPTERS)/run-a --pass run-2gpu=$(N51_ADAPTERS)/run-2gpu --pass run-qlora=$(N51_ADAPTERS)/run-qlora --pass bad=$(N51_ADAPTERS)/bad
gate-n51:  ## N5.1: score the passes and run the promotion gate (results/n51/gate.json; CPU)
	python -m t2s gate $(N51) --data data/processed --results results/n51
serve-bench:  ## N5.1: one serving setup through ibench (SETUP=base|single|multi|base-again; Kaggle)
	@test -n "$(SETUP)" || { echo "usage: make serve-bench SETUP=base|single|multi|base-again"; exit 2; }
	CUDA_VISIBLE_DEVICES=0 python -m t2s serve-bench $(N51) --setup $(SETUP) --data data/processed --adapters $(N51_ADAPTERS) --results results/n51
serve-report:  ## N5.1: p50/p95 per setup and level and the multi-LoRA overhead (results/n51/serving.json; CPU)
	python -m t2s serve-report $(N51) --results results/n51
land-n51:  ## N5.1: validate the Kaggle zip and land it in results/n51 (ZIP=path/to/n51_results.zip)
	@test -n "$(ZIP)" || { echo "usage: make land-n51 ZIP=path/to/n51_results.zip"; exit 2; }
	uv run python -m t2s land "$(ZIP)" --node N5.1
# N6.1 dashboard: site/index.html from committed results only (t2s.site); site-check fails on a stale page.
.PHONY: site site-check diagrams
site:
	uv run python -m t2s.site build
site-check:
	uv run python -m t2s.site check
# N6.1 diagrams: docs/assets/system-design.svg, architecture.svg and dataflow.svg from t2s.diagrams.
diagrams:
	uv run python -m t2s.diagrams build

# Installing on Kaggle (D-3)

Kaggle's GPU image ships its own CUDA build of torch (and transformers). Installing this project must not replace it.

- `pyproject.toml` keeps torch, transformers, peft, accelerate and datasets out of the package metadata. They live in the `train` dependency group, which only `uv sync` installs (laptop and CI, with CPU torch on Linux).
- On Kaggle, never `uv sync`, and never `pip install .[...]` or `uv pip install -e .` without `--no-deps`. Either could resolve a CPU or a different CUDA torch.

In a notebook cell:

```bash
git clone https://github.com/biplob819/train-to-serve && cd train-to-serve
python -m pip install --no-deps -e .  # t2s only; Kaggle's torch, transformers, numpy and pyyaml stay
python -c "import peft" 2>/dev/null || python -m pip install --no-deps "peft>=0.13"
python -m pip uninstall -y torchao      # Kaggle's torchao 0.10.0 breaks peft 0.21's get_peft_model (N2.1 attempt 1)
python -m t2s peft-check --config configs/train/lora_1gpu.yaml   # the run's LoRA path on a tiny CPU model
python -c "import torch, transformers, peft; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), transformers.__version__, peft.__version__)"
```

Record the printed versions in the run's registry config and in docs/compute-log.md. The code needs transformers 4.56 or later (it passes `dtype=` when building a model). If Kaggle's version is older, the N2.1 pre-run review (L-9) decides the fix before any GPU hours are spent.

## N2.1: the eval runs in a separate vLLM venv (D-9)

notebooks/kaggle/n21_lora_1gpu.ipynb trains with Kaggle's own torch, as above, and runs the held-out generation with vLLM in its own venv (`/tmp/vllmvenv`), following inference-bench's reviewed pattern: the vLLM build is chosen from the driver's CUDA version, and t2s goes into the venv with `--no-deps`. vLLM is pinned on both paths (`vllm==0.34.0` from PyPI on a CUDA 13 driver, the CUDA 12.9 build of 0.32.0 otherwise). A failed vLLM install fails setup, and `t2s vllm-smoke` (4 base prompts, then a zero adapter that must change no output and a seeded random adapter that must change one) runs before any training and publishes its report as `results/n21/smoke.json`. An optional Kaggle secret `HF_TOKEN` is used for Hub downloads if it is attached, and never printed. Every step runs as its own process group, killed with all its children at its budget, with `CUDA_VISIBLE_DEVICES=0`, so the Trainer never wraps DataParallel over the second T4 and training's GPU memory is freed before vLLM starts. The notebook writes `results/n21/session.json`, `pip-freeze.txt` (kernel) and `pip-freeze-vllm.txt` (venv) for docs/compute-log.md; if any step fails (setup and the smoke included), session.json records `failed_step` and the error tail, the zip is still written (by the notebook itself if t2s never installed), and the last cell prints a FAILED banner instead of raising.

## N2.1 attempt 1: Kaggle's torchao (2026-12-09)

Kaggle's GPU image (python3.13, torch 2.11.0+cu130, peft 0.21.2) ships torchao 0.10.0. peft 0.21.2 raises `ImportError: Found an incompatible version of torchao` for any torchao older than 0.16 whenever `get_peft_model` wraps a layer, so the first run failed at train-run-a. The notebook's setup now removes torchao from the kernel (nothing here uses it; peft and transformers treat an absent torchao as optional) and asserts it is gone, then runs `t2s peft-check` in the kernel and in the vLLM venv. Installing a newer torchao instead is avoided: its wheels are built against one torch release, and Kaggle's CUDA torch must stay. Every install goes through the kernel's own Python (`{PY} -m pip`, `{PY} -m uv`), never a `pip` or `uv` found on PATH.

## N3.1: two T4s, one process per GPU (D-14)

notebooks/kaggle/n31_lora_2gpu.ipynb keeps every N2.1 fix (the torchao removal and `t2s peft-check`, installs through the kernel's own Python, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, setup refusing an earlier session's files, Save Version → Save & Run All, one wrapper for every step with process-group kills, the FAILED banner, the zip always written) and has no vLLM venv (no eval in N3.1: OD-7 (a), D-15). Setup refuses a session with fewer than two GPUs. The 2-GPU steps run with `CUDA_VISIBLE_DEVICES=0,1` under `t2s launch --nproc 2` (torchrun standalone, `--max-restarts 0`, rendezvous on 127.0.0.1): rank r binds `cuda:r`, samples its own GPU with `nvidia-smi --id=r`, and rank 0 alone writes the registry and the results. The 1-GPU baseline runs in the same session with `CUDA_VISIBLE_DEVICES=0`, so the Trainer never wraps DataParallel (the run refuses if it sees two GPUs in one process). `t2s dist-check` runs before prep: the run's DDP path on a tiny model for 2 steps and a timed all-reduce of the run's LoRA size on NCCL, with NCCL's version, P2P access and `nvidia-smi topo -m` recorded. No NCCL variable is set. The dist-check's process group times out after 120 s, so a hung collective ends with NCCL's own message well inside the 10-minute dist-check budget. The training runs keep 600 s against their 160-minute budgets. The zip is `n31_results.zip` (top folder `n31/`), landed with `t2s land ZIP --node N3.1`. Since the pre-run review of `t2s-n31-v1`, four things changed:
- The clone is in `/tmp/t2s-clone`, outside the saved folder (L-20), so only the two zips and `/kaggle/working/n31` are saved.
- Setup stops before any install unless the clone's `docs/prereg.md` has the reviewed sha256 (`PREREG_SHA256`).
- `OMP_NUM_THREADS=1` is set for every step, and each rank records it.
- A step over budget gets SIGTERM, then SIGKILL 30 s later, sent to every process it started, torchrun's workers included. torch 2.11 starts the workers in their own sessions, so killing the process group is not enough (L-19). The wait for the step's output pipe is bounded, so the most an overrun step can take is its budget plus about 40 s. A process is signalled only while it is still the one recorded: its PID and its start time must both match, so a reused PID is never hit, and neither is the kernel or its group. session.json records `pid_max`.

## N4.1: LoRA against QLoRA on one T4 (D-17, D-18, D-19)

notebooks/kaggle/n41_lora_vs_qlora.ipynb copies N3.1's step runner word for word (a test compares the functions' syntax trees): the per-step budgets, SIGTERM then SIGKILL to every process a step started, the bounded pipe wait, processes known by PID and start time, the clone in `/tmp/t2s-clone` (L-20), the prereg sha256 check before any install, `OMP_NUM_THREADS=1`, the FAILED banner and the zip always written. Every step runs on one T4 (`CUDA_VISIBLE_DEVICES=0`); there is no `t2s launch`. The CPU count is `os.cpu_count()` and the affinity mask (L-21). `PREREG_SHA256` pins the committed docs/prereg.md with the owner's Amendment 2 (D-18); a test checks the pin against the file, so any prereg edit needs a new pin and a new pre-run review. The tag `t2s-n41-v1` is made only after the review is READY.

Setup adds two things to N2.1's: bitsandbytes 0.50.2 installed with `--no-deps` (its manylinux wheel ships `libbitsandbytes_cuda130.so` with `sm_75`; it needs only torch, numpy and packaging, all in the image), and `t2s quant-check`, which loads the model in 4-bit on the T4, checks for `Linear4bit` layers, runs the k-bit preparation and LoRA and one fp16 forward and backward pass, and writes `results/n41/quant_check.json`, pass or fail. Both runs' LoRA paths go through `t2s peft-check` first. vLLM is in its own venv as in N2.1, and the venv must import `t2s.methods` (the generate step's guard reads Amendment 2 through it). The steps are setup, vllm-smoke, prep, train-lora, train-qlora, generate (base, run-lora and run-qlora in one vLLM engine on the fp16 base), report (`t2s method-report`), full-fit (the OD-1 b probe, D-19: `t2s full-fit` loads Qwen2.5-0.5B-Instruct for full training, runs one forward, backward and AdamW step on the longest micro-batch and writes `results/n41/full_fit.json`, fits or does not fit; 15 min budget, after the report so its failure cannot cost the comparison) and package. Budgets sum to 515 min (8.58 h); about 2.6-3.2 h expected. The zip is `n41_results.zip` (top folder `n41/`), landed with `t2s land ZIP --node N4.1`.


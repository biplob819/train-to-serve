# N3.1: 2-GPU scaling

## Problem
M3 of the Tech Spec, graph row N3.1: LoRA on 2 GPUs against 1, with the scaling efficiency against the ideal 2x and the memory per GPU. The PRD's goal 2 asks for the throughput, the speed-up against the ideal 2x, the GPU memory per device, and the time and cost to a target loss. The prereg already holds the owner's threshold: "2-GPU scaling efficiency of at least 70% of ideal (or the page explains why not)". The hardware is Kaggle's GPU T4 x2: two 15 GiB T4s (sm75, no bf16, no FlashAttention-2), connected over PCIe with no NVLink, in one session of at most 12 h, under a 30 GPU-hour weekly quota that this repo shares with the other three. inference-bench's N3.1 may use up to 20 of those hours in the week from 2026-12-12, so this node's run is kept small.

Everything up to the measured run is built and tested on the CPU, with 2 processes over gloo. The measured run is one saved Kaggle version (Save Version → Save & Run All), as for N2.1. The owner answered the open decisions below on 2026-12-09 (D-15), and the answers are in docs/prereg.md's amendment. A pre-run review (L-9) comes before the run.

## What N2.1 measured (the facts this builds on)
From results/n21 (landed ae83b88, tag `t2s-n21-v3`, Kaggle 2x T4, one GPU used):
- Qwen2.5-1.5B-Instruct at 989aa798, fp16 frozen base, fp32 LoRA (r 16, alpha 32, 7 projections), sdpa, non-reentrant gradient checkpointing, micro-batch 8 x accumulation 2 = global batch 16, 1,000 steps, seq_len 512, seed 0.
- run-a: 661.49 non-pad tokens/s over the whole run, 659.82 steady (after step 25); 3,650.0 s of training (3.65 s a step); 2,414,403 non-pad tokens (N2.1's collator count; see "Token counts" below). run-b: 659.81 and 659.88 tokens/s, 3,659.2 s, the same 2,414,403 tokens. So the same-session repeat agreed within 0.3%.
- About 1,109 padded tokens/s (the padding factor 1.68 from results/data/train_padding_laptop.json).
- Peak memory 10,730 MiB allocated and 13,946 MiB reserved (10.5 / 13.6 GiB) of the T4's 15,360 MiB; the memory probe on the longest micro-batch peaked at 10,507 MiB.
- Kernel: python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, datasets 4.8.5, driver 580.178.04 (CUDA 13.0), torchao 0.10.0 preinstalled (removed in setup, L-17).
- The trailing 50-step mean training loss of run-a is 0.2024 at step 1,000 (run-b 0.2023), and it first falls to 0.2125 (+5%) at step 623 in both runs (computed from train_metrics.jsonl; a test reproduces these numbers).

## Scope
Delivers capability TS-03 (graph: "FSDP or DeepSpeed ZeRO run; scaling efficiency vs ideal 2x; memory per GPU"). The strategy itself is the owner's open decision OD-1. The builder's recommendation is DDP, which would amend the PRD, graph and Tech Spec wording; see "Strategy" below.

- **Multi-process launch** (`t2s launch --nproc 2 -- <t2s command>`, src/t2s/dist.py): runs `python -m torch.distributed.run --standalone --nproc_per_node N --max-restarts 0 --local-addr 127.0.0.1 -m t2s <command>`. With `--max-restarts 0`, torchrun stops every worker when one fails, so a guard that raises on one rank ends the run on both. On the CPU, the same launcher runs 2 gloo processes; on Kaggle, 2 NCCL processes, one per T4.
- **2-GPU configs**: `configs/train/lora_2gpu_ddp.yaml` is `base: lora_1gpu.yaml` plus only the keys that must differ: `gpus: 2`, `dist_backend: ddp`, `grad_accum: 1` (8 x 1 x 2 = 16, the same global batch), the DDP settings set explicitly (L-9: `find_unused_parameters: false`, `backend: nccl`, `timeout_s: 600`), and `prereg_amendment: n31`. `configs/train/lora_2gpu_fsdp.yaml` is the FSDP2 variant (FULL_SHARD, one unit per decoder layer, activation checkpointing in `fsdp_config` rather than the Trainer's gradient checkpointing; see "Sources"). It is built and its arguments are tested, but only the GPU can run it (see "Only the GPU will show"). `train.load_config` follows `base:`, and `dist.comparable_problems` refuses a pair of configs that differ in anything else: model, revision, LoRA, seq_len, lr, schedule, warm-up, seed, steps, global batch, guards, or data.
- **Runtime checks in `t2s train`**:
  - The process world size must equal the config's `gpus`.
  - A 1-GPU config refuses to start when more than one CUDA device is visible, because the HF Trainer would wrap DataParallel; the notebook sets `CUDA_VISIBLE_DEVICES=0` for that step.
  - Each rank binds to `cuda:<LOCAL_RANK>` before the model moves, so two ranks never share a device.
  - After the Trainer wraps the model, the wrapper must be what the config asks for: `DistributedDataParallel` for DDP, an FSDP module for FSDP, none on 1 GPU. On this laptop the Trainer ignored an FSDP config and ran DDP without any error (CPU experiment, 2026-12-09), so this check is what catches a silent fallback.
- **Token counts:** a Trainer subclass counts the tokens each `training_step` really consumes: non-pad tokens (attention mask) and padded tokens (`input_ids.numel()`) per rank and per optimizer step. The collator's count (N2.1's `train_tokens`) includes one micro-batch per rank that the dataloader prefetches past the last step. So with 2 ranks it overcounts by 2 micro-batches and with 1 rank by 1, and it cannot be compared across world sizes. `step_tokens.jsonl` (per step: non-pad and padded tokens summed over ranks and micro-batches) is published per run. The scaling report requires the 1-GPU and 2-GPU sequences to be identical, step for step. That is the check that both runs trained on the same global batches. On the CPU, 2 gloo processes with accumulation 1 and 1 process with accumulation 2 consumed the same micro-batches and logged bit-identical losses for every step inside one epoch, on this suite's versions and on Kaggle's (experiment of 2026-12-09, reproduced by a test). At an epoch boundary they differ, because accelerate pads the last shard (`even_batches`), so the plan check refuses `max_steps x global batch` above one epoch. The measured run uses 16,000 of 99,485 examples.
- **Per-rank records:** rank 0 alone writes the registry, the adapter, the train summary and the results. Every rank's facts are gathered to rank 0 (`all_gather_object`). The train summary gets `world_size`, `dist_backend`, `wrapper`, and `ranks`, with one entry per rank: rank, local rank, device, GPU name, peak allocated and reserved memory, memory-probe peak, consumed non-pad, padded and label tokens, and tokens at the probe step. It also gets the totals (`consumed_tokens`, `consumed_padded_tokens`, `consumed_tokens_per_s`, `steady_consumed_tokens_per_s`, `consumed_padded_tokens_per_s`). N2.1's fields stay, with `train_tokens` summed over ranks.
- **Per-rank GPU sampling:** each rank polls nvidia-smi for its own device at 1 Hz (`gpu.smi_args(local_rank)` maps the local rank through `CUDA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes nvidia-smi's index the CUDA index). The rows are gathered to rank 0 and written to the run's gpu_samples.jsonl in ibench's GPU_SAMPLES columns, with `gpu_idx` telling the devices apart. A run must have samples from each of its devices.
- **`t2s dist-check`** (under `t2s launch --nproc 2`, before any measured training; L-17, the run's own path in the target environment). It writes `results/n31/dist_check.json`, pass or fail, and exits 1 on any problem. It checks:
  - an `all_reduce` correctness check;
  - the time for an `all_reduce` of an fp32 buffer the size of the run's LoRA gradients: 18,464,768 parameters for Qwen2.5-1.5B at r 16 on the 7 projections, computed from the model's config.json, so no weights are downloaded. That is 73.9 MB, and N2.1's adapter file is 73.9 MB too (a test ties the two). It gives the communication time DDP adds per optimizer step if none of it overlaps the backward pass;
  - the run's LoRA path on a tiny random Qwen2 model under the run's strategy for 2 optimizer steps: fp16 with the gradient scaler on CUDA, gradient checkpointing, a finite loss, and LoRA weights identical on both ranks after the steps (DDP keeps them in sync);
  - and it records the NCCL version, whether GPU 0 can access GPU 1 directly (P2P), the `NCCL_*` variables as found, and each rank's device.
- **Scaling report** (`t2s scaling-report`, src/t2s/scaling.py): reads both runs' summaries and step tokens, and writes `results/n31/scaling.json` pass or fail (metric below).
- **Measured-run guard:** a config with `prereg_amendment: n31`, or `t2s train --prereg n31` for the same-session 1-GPU baseline, refuses unless:
  - docs/prereg.md passes N2.1's check;
  - it holds "## Amendment 1: N3.1 2-GPU scaling" with each of the ten slots present and filled (`OWNER TO SET` now counts as an unfilled slot everywhere, in the W0.1 check too);
  - and the slots that name a config value agree with the config: Strategy, Model, Global batch and Steps.

  `t2s dist-check` and `t2s scaling-report` refuse on the same check. Until the owner answered, the amendment was a draft outside docs/prereg.md, so docs/prereg.md stayed filled for every other node (inference-bench's pattern). The answers went into docs/prereg.md on 2026-12-09 (D-15) and the draft was removed.
- **Kaggle notebook** notebooks/kaggle/n31_lora_2gpu.ipynb, built from N2.1's with every fix kept:
  - the torchao removal and its assertion, then `t2s peft-check` (in the kernel; there is no vLLM venv unless OD-7 asks for an eval);
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`;
  - the refusal of a non-empty /kaggle/working;
  - Save & Run All;
  - one wrapper for every step, with `failed_step` and the error tail in session.json;
  - the zip always written (by the notebook itself if t2s never installed), and a `package` failure recorded;
  - the FAILED banner, never a raise;
  - the optional `HF_TOKEN` secret, never printed;
  - process-group kills at each step's budget;
  - installs through the kernel's own Python.

  New in N3.1: `CUDA_VISIBLE_DEVICES=0,1` for the 2-GPU steps and `0` for the 1-GPU step; `t2s dist-check` before prep; the results under `results/n31`, and the zips `n31_results.zip` and `n31_adapters.zip`. The steps, in order, are setup, dist-check, prep, train-2gpu, train-1gpu, scaling and package. The 2-GPU run goes first because it is the new number: if the session is lost later, N2.1's run-a is still a cross-session baseline.
- **`t2s land --node N3.1`** (src/t2s/land_n31.py, reusing land.py's zip inspection and extraction): the zip is untrusted. It must have one top folder `n31/` and only the files the N3.1 notebook writes. It may not hold weights. It is checked for provenance against the tag (commit, prereg at the tag equal to the working tree's, config hashes of both configs read from the tag, data hash, model and revision, T4 on every rank, both ranks' GPU samples, the dist-check passed). `scaling.json` is recomputed from the landed summaries and must match. A run with `failed_step` set lands as partial and holds nothing a later step writes, nor the run files of the training step that failed (`t2s train` writes them only when it finishes; dist-check and scaling-report write their report pass or fail, so a failed step's report stays and its problems become notes). A run lands in results/n31 only, never over an existing one. The tool drafts the compute-log row ($0, Kaggle hours and device-hours) and prints the next commands. It never commits.
- **Contract proof:** tests/test_n31_scaling_run.py skips until a measured results/n31 is committed, then recomputes the scaling report from the committed files and checks the run's facts. A committed failed or partial run fails it and names the step.

Does not deliver:
- DeepSpeed ZeRO (OD-1 option d; it adds a package that Kaggle's image does not ship, and its fp16 engine casts the trainable LoRA weights to fp16, unlike the fp32 LoRA of N2.1).
- A profiler trace of the communication share. The Tech Spec says "where the profiler gives it". The dist-check's measured all-reduce time gives an upper bound on DDP's added time instead, labelled as an estimate.
- An eval of the 2-GPU adapter, unless OD-7 asks for one.
- Multi-node training (PRD: cut).

## Strategy (OD-1, the owner's; recommendation DDP)
With LoRA, the 1.5B base fits on one T4 (N2.1's peak was 10.5 GiB allocated), and only the LoRA weights train.
- **DDP:** each GPU holds the whole fp16 base and the fp32 LoRA weights. Each optimizer step all-reduces the 73.9 MB of LoRA gradients once (accumulation 1), mostly overlapped with the backward pass. That is under 1% of a 3.65 s step if PCIe gives even 1 GB/s with no overlap. The question is what is left after that.
- **FSDP FULL_SHARD:** shards the 3.1 GB fp16 base. It then all-gathers each layer's weights in the forward pass and again in the backward pass (and once more for the recompute under activation checkpointing), and reduce-scatters the LoRA gradients. That moves about 6-9 GB per micro-batch over PCIe, against 73.9 MB for DDP. It saves memory that this model does not need saved, and it costs throughput, which is the quantity being measured.
- **ZeRO-2:** shards only optimizer states and gradients, which are the LoRA weights' alone here, so it would behave like DDP with an extra package.

So DDP measures the best 2x T4 can do for this job, and FSDP would measure the cost of sharding a model that does not need it. Both are honest findings, and the second is what the owner-written decision "what FSDP / ZeRO shard, and why 2 GPUs fall short of 2x" talks about. Running both (option c) costs about 45-62 more minutes. Choosing DDP changes what the PRD, the graph row and the Tech Spec say ("FSDP or DeepSpeed ZeRO"), which is a scope change and so the owner's call.

## The scaling metric (precise)
- **Rate** R_n of an n-GPU run: the steady-state non-pad tokens per second, counted at the training step (`consumed`, above). It is the sum over every rank of the tokens consumed in optimizer steps 26 to S (S = `max_steps`), divided by (t_end - t_25), where t_25 is the end of optimizer step 25 and t_end the end of step S, both on rank 0's monotonic clock. The ranks synchronise in every step's all-reduce, so rank 0's clock is the run's clock. Steps 1-25 are left out (warm-up, the first allocations and NCCL setup), the same window as N2.1's `steady_tokens_per_s` (`probe_steps: 25`). Model load, the memory probe and the adapter save are outside the window.
- **Scaling efficiency** E = R_2 / (2 x R_1), with R_1 from the 1-GPU run and R_2 from the 2-GPU run. The two runs must have the same global batch (micro-batch x accumulation x world size = 16 in the recommended plan), the same steps (1,000), seed, data, model and settings. Their `step_tokens.jsonl` must be identical step for step, in both non-pad and padded tokens, so both runs did the same work. When any of that fails, the report says `comparable: false` with the reasons and gives no PASS or FAIL.
- **Verdict:** PASS when E >= the prereg's 70% (parsed from docs/prereg.md, "at least 70% of ideal"), FAIL otherwise, published either way. Which run and which rate the threshold applies to is OD-8.
- **Also reported:**
  - whole-run efficiency (all S steps; all consumed tokens over the Trainer's wall time);
  - padded tokens/s (the compute actually done);
  - samples/s and seconds per step;
  - per-GPU peak allocated and reserved memory (each rank) and the memory probe's peak;
  - device-hours (training wall time x world size);
  - the time and device-hours to the target loss (OD-9: the first step at which the trailing 50-step mean training loss is at or below the target, as wall time from the start of training);
  - the dist-check's all-reduce time, and the efficiency it alone would allow (upper bound, no overlap);
  - R_1 against N2.1 run-a's steady rate (659.82; N2.1 counted at the collator, which shifts both ends of the window by one prefetched micro-batch, under 0.1%), as a cross-session check, not a gate.
- **Per-run metrics on failure (L-15).** A run that fails, or that a guard stops (non-finite loss, projected over budget, a world-size or wrapper mismatch), writes no train summary. The scaling report then refuses ("missing run"), the session lands partial, and nothing is extrapolated from the steps it did. No retries: each run runs once, a relaunch is a new run id in the append-only registry, and two runs are never merged. If a rank reports no GPU samples, the landing refuses it as a full run.

## Which N2.1 result is the baseline
N2.1's run-a (20261209T074609-54498612, 659.82 steady non-pad tokens/s) is the reference 1-GPU number. The builder recommends re-measuring the 1-GPU rate in the same session with N2.1's exact config (`configs/train/lora_1gpu.yaml`, config hash 14e6bab5…) and using that as R_1, with run-a reported as the cross-session check. Kaggle gives no guarantee that two sessions get the same host, PCIe topology, clocks or thermal state. N2.1's same-session repeat agreed within 0.3%, but nothing yet says how far two sessions differ. With the same config and seed, the re-measured run must also consume the same tokens per step as run-a did. Using run-a alone (OD-5 b) saves about 62 minutes and leaves the cross-session difference inside the efficiency.

## Run plan and GPU hours (the recommended answers; each OD changes it as listed)
One saved Kaggle version on GPU T4 x2. The expected times are derived from N2.1's measured 3,650 s of training per 1,000 steps on one T4:

| Step | Budget (min) | Expected (min) |
| --- | --- | --- |
| setup (clone, install t2s, remove torchao, peft-check) | 20 | 2-3 |
| dist-check (all-reduce, tiny-model DDP on both T4s) | 10 | 1-2 |
| prep (download, pin the eval ids, hash check) | 15 | 1 |
| train-2gpu (DDP, 1,000 steps, global batch 16) | 160 (in-run guard at 120 min of training) | 33.5-45 |
| train-1gpu (N2.1's config, same session) | 160 (in-run guard at 120 min of training) | 62 |
| scaling report | 5 | under 1 |
| package (zips) | 5 | 1 |
| **Total** | **375 min = 6.25 h cap** | **about 101-113 min = 1.7-1.9 h** |

- 2-GPU training time is 3,650 s / 2 / E: 32 min at E = 0.95 and 43.5 min at E = 0.70, plus about 1.5 min for model load and the probe.
- The in-run guard (120 minutes of training) trips only below E = 0.25. Low efficiency is a finding and must be measured, not cut off (Tech Spec §9).
- **Device-hours:** about 1.0 for the 1-GPU run and 1.1-1.5 for the 2-GPU run (2 x 33.5-45 min).
- **Kaggle quota:** session hours, which is what N2.1 logged. Whether T4 x2 draws the quota at the session rate, as the builder expects, is listed under "Only the GPU will show".
- **Week of 2026-12-09:** N2.1 used about 2.63 h of the 30 (attempt 1 about 0.17 h, attempt 2 2.46 h). This plan expects 1.7-1.9 h, 6.25 h at the worst case of every step's budget, and leaves the 20 h that inference-bench's N3.1 may use from 2026-12-12.
- **Changes by option:**
  - FSDP as well (OD-1 c): +45-62 min (E 0.5-0.7).
  - 300 steps (OD-4 b): total about 37-40 min (0.65 h), and no time to target loss.
  - Two pairs in ABBA order (OD-6 b): +95-107 min.
  - An eval of the 2-GPU adapter (OD-7 b): +15-20 min (vLLM venv, smoke, one pass); with the promotion rule (OD-7 c): +25 min.
  - No same-session baseline (OD-5 b): -62 min.

## DDP, FSDP, gradient checkpointing and fp16 on 2x T4 with Kaggle's versions
Checked on 2026-12-09 in a scratch venv with Kaggle's exact versions (python 3.13, torch 2.11.0 CPU build, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0) and in this suite's (torch 2.15.0, transformers 5.26.0, peft 0.22.0, accelerate 1.16.0):
- **DDP + LoRA + non-reentrant checkpointing under the Trainer:** runs with 2 gloo processes on both stacks, and the wrapper is `DistributedDataParallel`.
  - The Trainer sets `find_unused_parameters` to True when the model is not a `PreTrainedModel` (a `PeftModel` is not; transformers 5.20.2 trainer.py `_build_accelerator_args`). With non-reentrant checkpointing that works, but it searches the autograd graph every step, so the config sets it to False explicitly. The comment in that code cites transformers PR #4659 (find_unused_parameters breaks reentrant checkpointing), and N2.1 already uses non-reentrant checkpointing.
  - `average_tokens_across_devices` (default True) all-reduces the label-token count, so the DDP loss is normalised over the global batch, the same as one GPU with accumulation. The experiment's identical losses show it.
- **FSDP through the Trainer cannot be tested on this machine:** FSDP1 tries the Mac's MPS device and refuses (`sync_module_states`), and FSDP2's config was silently ignored on the CPU and the run came back wrapped in DDP. So the wrapper check is required, and FSDP is GPU-only.
  - Called directly with a CPU device mesh, FSDP2 `fully_shard` (torch 2.11.0) runs a forward and backward pass on a peft model with a frozen fp16 base and fp32 LoRA, with and without `MixedPrecisionPolicy(param_dtype=float16, reduce_dtype=float32)`.
  - Its dtype rule covers trainable parameters only (`_fsdp_param_group.py`: "FSDP expects uniform original parameter dtype"). FSDP1's flat parameters require one dtype per unit (`_flat_param.py`: "Must flatten tensors with uniform dtype"), so FSDP1 would need the LoRA modules wrapped apart from the fp16 base, which is why the FSDP config is FSDP2.
  - transformers warns that with FSDP, `gradient_checkpointing` adds a redundant all-gather in the backward pass and recommends `activation_checkpointing` in `fsdp_config` (training_args.py, citing transformers issue #30404).
  - accelerate 1.15.0 gives FSDP2 a plain grad scaler instead of `ShardedGradScaler` (accelerator.py: "FSDP2 doesn't use ShardedGradScaler"). Whether that unscales sharded fp16 gradients correctly on CUDA is only for the GPU to show.
- **fp16 on the T4:** no bf16 (Tech Spec §9). DDP keeps the fp32 LoRA weights and the GradScaler exactly as N2.1 ran them.
- **NCCL over PCIe without NVLink:** NCCL uses its P2P transport over PCIe when the GPUs allow it, or goes through host memory (`NCCL_P2P_DISABLE`, `NCCL_P2P_LEVEL`). PyTorch forum reports of multi-GPU hangs fixed by `NCCL_P2P_DISABLE=1` exist for consumer cards, and at least one Kaggle thread reports that the flag did not help there. The run sets no NCCL variable: dist-check records what NCCL finds and P2P access, measures the all-reduce, and fails in its first minutes if NCCL hangs (its 10-minute budget, with `timeout_s: 600` for the process group).

## Only the GPU will show (for the pre-run reviewer)
- That NCCL starts and all-reduces on Kaggle's 2x T4 with the default settings (P2P or not), and the all-reduce bandwidth over that PCIe path.
- The overlap of DDP's gradient all-reduce with the backward pass under non-reentrant checkpointing and the fp16 GradScaler on CUDA, and so the measured efficiency itself.
- Peak memory per GPU under DDP (expected close to N2.1's 10.5 GiB allocated per GPU: the same micro-batch, plus DDP's gradient buckets of about 74 MB).
- The 2-GPU rate itself (the estimate assumes E between 0.70 and 0.95).
- That nvidia-smi `--id=1` reads GPU 1 under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and that both samplers keep 1 Hz while both GPUs train.
- That Kaggle charges T4 x2 against the weekly quota by session hour.
- For FSDP (only if OD-1 picks it): that the Trainer applies FSDP2 on CUDA with fp16 (the wrapper check refuses otherwise), FSDP2 with the fp32 LoRA under a plain GradScaler, activation checkpointing through `fsdp_config`, and saving the adapter from sharded weights.
- That the N2.1 config re-run in a new session gives the same per-step tokens as run-a (it should, with the same seed and data) and a rate near 660 tokens/s.

## Sources (read 2026-12-09)
- transformers 5.20.2 `trainer.py` `_build_accelerator_args` (find_unused_parameters; comment citing https://github.com/huggingface/transformers/pull/4659) and `training_args.py` (FSDP and gradient_checkpointing warning citing https://github.com/huggingface/transformers/issues/30404; `average_tokens_across_devices`), installed from PyPI in the scratch venv.
- torch 2.11.0 `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py` and `torch/distributed/fsdp/_flat_param.py` (dtype rules); accelerate 1.15.0 `accelerator.py` (FSDP2 grad scaler).
- NCCL environment variables (P2P transport over NVLink or PCI, `NCCL_P2P_DISABLE`, `NCCL_P2P_LEVEL`): https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2203/user-guide/docs/env.html
- Reports of DDP hangs fixed by disabling NCCL P2P, and not fixed on a Kaggle notebook: https://discuss.pytorch.org/t/ddp-training-on-rtx-4090-ada-cu118/168366 , https://discuss.pytorch.org/t/single-machine-ddp-issue-on-a6000-gpu/134869 , https://discuss.pytorch.org/t/one-gpu-always-stucks-hangs-when-using-nccl-while-gloo-not/181111
- The CPU experiments above: scratchpad/ts-n31/exp (ddp_exp.py, fsdp2_exp.py). Their findings are reproduced by tests/test_n31_dist.py, so the claims do not rest on the scratchpad.

## Open owner decisions
Each has options and the builder's recommendation; none was decided by the builder. **Answered by the owner on 2026-12-09 (D-15): the recommended option of every OD** (OD-1 (a) DDP only, OD-2 (a) Qwen2.5-1.5B-Instruct, OD-3 to OD-10 (a), OD-9 reported and not judged). The answers are in docs/prereg.md, "Amendment 1: N3.1 2-GPU scaling"; the questions and answers are quoted word for word in D-15.

- **OD-1 Strategy.** (a) DDP only. (b) FSDP2 FULL_SHARD only. (c) DDP and FSDP, two 2-GPU runs. (d) DeepSpeed ZeRO-2. *Recommended: (a).* For LoRA on a model that fits one T4, DDP measures what 2x T4 can do. This needs the owner to amend "FSDP or DeepSpeed ZeRO" in the PRD, the graph row and the Tech Spec. (c) adds the cost of sharding (+45-62 min). (b) measures only that cost. (d) adds an install and casts the LoRA weights to fp16.
- **OD-2 Model.** (a) Qwen2.5-1.5B-Instruct, N2.1's model. (b) Qwen2.5-0.5B-Instruct, as D-2 says for scaling runs. *Recommended: (a).* It is the model that is served, N2.1 is its cross-check, and its 10.5 GiB per GPU makes the memory column mean something. It amends D-2's "0.5B for scaling runs". (b) keeps D-2 as written but needs its own same-session 1-GPU baseline, at a pinned revision (inference-bench pins 7ae55760…).
- **OD-3 Global batch.** (a) 16: 8 x 1 x 2 GPUs against N2.1's 8 x 2 x 1. (b) 32: 8 x 2 x 2 against 8 x 4 x 1. *Recommended: (a).* It gives the same micro-batches and examples per step as N2.1, checked step for step. (b) halves the all-reduces per example, which flatters efficiency, and N2.1 is no longer a reference.
- **OD-4 Steps.** (a) 1,000. (b) 300. *Recommended: (a).* The loss curves then line up with N2.1, and the time to the target loss can be measured. (b) saves about 60 minutes but measures throughput only, over a 275-step window.
- **OD-5 1-GPU baseline.** (a) Re-measured in the same session with N2.1's exact config, with N2.1 run-a as a cross-session check. (b) N2.1 run-a alone. *Recommended: (a)* (62 min). (b) leaves the session-to-session difference inside the efficiency.
- **OD-6 Repeats.** (a) One 2-GPU run and one 1-GPU run. (b) Two of each in ABBA order (2, 1, 1, 2), with a spread rule the owner sets (for example, the two efficiencies within 3 points). (c) The 2-GPU run twice. *Recommended: (a).* N2.1's same-session repeat agreed within 0.3%. (b) +95-107 min, (c) +34-45 min.
- **OD-7 Quality of the 2-GPU adapter.** (a) Not evaluated here; the adapter is kept outside git for N5.1. (b) One vLLM pass on the 3,579 rows, reported beside N2.1's run-a, with no threshold. (c) The promotion rule against a same-session base pass. *Recommended: (a).* Quality is not in N3.1's deliverable, and the data and seed are N2.1's. (b) +15-20 min, (c) +25 min, and either needs the vLLM venv in this notebook.
- **OD-8 What the 70% applies to.** The prereg's "at least 70% of ideal" stays as committed. (a) The steady-state efficiency E of the DDP run (steps 26-1,000, same session, same global batch and steps). (b) The whole-run efficiency, warm-up included. (c) Each strategy's own E if OD-1 picks (c), both judged at 70%. *Recommended: (a)* (or (c) with (a)'s definition if OD-1 is (c)).
- **OD-9 Target loss** (PRD: time and cost to a target loss). (a) A trailing 50-step mean training loss at or below 0.2125: N2.1 run-a's final 0.2024 plus 5%, which both N2.1 runs first reach at step 623. (b) At or below 0.2024 (the final value; reached at step 646, on a noisy plateau). (c) None: report the time to 1,000 steps only. *Recommended: (a),* reported, not a pass or fail threshold.
- **OD-10 When, and how many Kaggle hours.** (a) Run before 2026-12-12, capped at one session (6.25 h by the step budgets, about 1.9 h expected). (b) Wait until inference-bench's N3.1 hours are spent. *Recommended: (a).* It is under 10% of the week's quota and finishes before inference-bench's window opens.

## For the write-up (pre-run review of t2s-n31-v1, minors with no code change)
These go into the N3.1 page and case study as stated limits:
- **Checkpoint saves sit inside the steady window (minor 1).** Both runs save a checkpoint every 250 steps, which puts saves at steps 250, 500, 750 and 1,000 inside steps 26 to 1,000 (the window ends when training returns, after the step-1,000 save). N2.1 did the same. The save time counts in both R_2 and R_1. The write-up says so and gives the save times if the run files show them.
- **The fp16 base under DDP first runs in train-2gpu itself (minor 4, in the reviewer's words).** "The dist-check's tiny model has an fp32 base, so DDP over the frozen fp16 base with fp32 LoRA is first run in train-2gpu itself. N2.1 showed that fp16-base plus fp32-LoRA path on a T4, DDP buckets only the trainable fp32 LoRA weights, and a failure there would show in the first minutes and land partial, so nothing is needed before the run." The measured run went through it with no failure (RUN-STATE, "Result").
- **Losses will not match bit for bit (minor 6; reworded after the re-check).** The main cause is LoRA dropout (0.05):
  - on 2 GPUs, both ranks start from seed 0, so their dropout streams are identical and the two micro-batches of a step get the same masks;
  - on 1 GPU, the step's second micro-batch continues the one stream, so it gets different masks;
  - the all-reduce's reduction order and fp16 arithmetic come second.

  The CPU check that gave identical losses ran with dropout 0. So the two loss curves agree only closely. Comparability rests on the per-step token counts, which must be identical, never on the losses.
- **OMP_NUM_THREADS differs from N2.1's run-a (minor 2, note).** The same-session 1-GPU run now sets `OMP_NUM_THREADS=1`, and N2.1's run-a did not. This touches only the cross-session check against run-a, which is reported and not judged. The efficiency compares the two N3.1 runs, which both run with 1.
- **A guard trip lands partial with no verdict (minor 7).** If a run stops on a guard (non-finite loss, projected over budget, a world-size or wrapper mismatch), it writes no train summary. The session then lands partial, the scaling report gives no E and no PASS or FAIL, and the page publishes it as a failed run (L-15). Nothing is extrapolated from the steps that ran.

The review's fixes that did change code: B1 and M1 (L-19, L-20), plus minors 2 (`OMP_NUM_THREADS=1` for both runs, recorded per rank and checked by the landing), 3 (setup checks the prereg's sha256 against `PREREG_SHA256` before any install) and 5 (the dist-check reads the model config for the LoRA size before the process group starts).

## Rejected alternatives
- HF `accelerate launch` with a config file instead of torchrun: one more file to keep in step, for the same single-node launch.
- `torch.multiprocessing.spawn` inside `t2s train`: the notebook's process-group kill, and torchrun's teardown of every worker when one fails, are simpler with one launcher process.
- Running the 1-GPU baseline on GPU 1 while the 2-GPU run uses both: impossible. Running it on GPU 1 in parallel with something else would contaminate both.
- Counting tokens at the collator: it includes prefetched micro-batches, so it differs between world sizes.

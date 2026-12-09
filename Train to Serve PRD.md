# Train to Serve PRD

Status: in build. Each capability is built node by node with Build Harness (see docs/graph/graph.md).

## Problem
A team wants a domain-tuned small model in production. It has to decide:
- full fine-tuning or LoRA / QLoRA
- whether a second GPU helps, and by how much
- how to serve several fine-tuned versions without one GPU per version
- how to stop a regression from reaching users.

Tutorials stop at "training finished". This project goes from data to a served, evaluated, versioned endpoint, with numbers at each step.

## Users
- **ML engineer / solutions architect:** wants a recipe for tuning and serving a small model on limited GPUs.
- **Platform PM:** wants to know what each step costs and where quality is checked.

## Goals
1. **One task, one dataset.** Pick an open dataset with a clear metric (for example structured extraction or domain QA), licence checked on day 1. Write a data card.
2. **Measure scaling.** LoRA-tune a 0.5B-1.5B model on 1 GPU, then on 2 GPUs (Kaggle 2x T4) with PyTorch DDP. (Amended from "PyTorch FSDP or DeepSpeed ZeRO": the owner chose DDP on 2026-12-09 (D-15), answering "DDP only (Recommended)" to "the 1.5B model with LoRA already fits on one T4, so FSDP would mostly measure the overhead of splitting up a model that doesn't need it. Plain DDP (data parallel) measures the best that 2x T4 can do.") Report throughput (samples or tokens per second), the speed-up against the ideal 2x, GPU memory per device, and time and cost to a target loss.
3. **Compare methods.** LoRA vs QLoRA (4-bit base) on memory, speed and final quality. A full fine-tune of the smallest model only if it fits on the free GPUs.
4. **Serve several versions.** Serve 2-3 LoRA adapters (for example 3 training checkpoints or 2 tasks) from one vLLM server with multi-LoRA. Measure the latency cost against serving the base model alone.
5. **Gate quality.** EvalKit scores each adapter against the base model on a held-out set. A promotion rule (pre-registered) decides which adapter becomes the default; a regressed adapter is blocked.
6. **Version everything.** Every run records its config, data hash, seed, metrics and adapter hash in a run registry.

## Success thresholds (written in docs/prereg.md before the first run)
- 2-GPU scaling efficiency of at least 70% of ideal (prereg) (or the page explains why not).
- The tuned adapter beats the base model by at least 5 points (prereg) on the held-out metric.
- Multi-LoRA serving adds no more than 20% (prereg) to p50 latency against the base model alone.
- If a threshold fails, the page says so.

## Scope
**Build**
- A training script with a 1-GPU and a 2-GPU mode (DDP; D-15), config files and a run registry (SQLite or JSON).
- An evaluation step (EvalKit) and the promotion rule.
- A serving config for vLLM multi-LoRA, plus a small latency benchmark (reusing project 1's harness).
- The dashboard (below).

**Cut (say so on the page)**
- Multi-node training.
- Pretraining or models above about 2B parameters.
- RLHF / GRPO (already shown in Gemma Grounded Health; linked, not repeated).
- A real user-traffic canary: the promotion rule runs on held-out data only.

**Later**
- NeMo framework version of the same run, for an NVIDIA-stack comparison.
- Feed the training jobs into project 4's scheduler as its training workload (gang-scheduled 2-GPU jobs).

## How it works
1. Data prep: download, clean, split, hash; write the data card.
2. Train: the same config runs on 1 or 2 GPUs; metrics stream to the run registry.
3. Evaluate: EvalKit scores each checkpoint; the promotion rule picks the default.
4. Serve: vLLM loads the base model plus the adapters; the benchmark measures latency per adapter.
5. Report: the dashboard builder reads the registry and benchmark results.

Stack: Python, PyTorch, Hugging Face Transformers / PEFT, DDP (D-15; FSDP or DeepSpeed in the original scope), bitsandbytes (QLoRA), vLLM, EvalKit, SQLite, Plotly.

## Dashboard
A static site on GitHub Pages:
- **Scaling:** throughput and memory per GPU, 1 vs 2 GPUs, against the ideal 2x line.
- **Training runs:** loss curves per run, filterable by method (LoRA / QLoRA) and GPU count.
- **Quality:** EvalKit score per checkpoint against the base model, with the promotion decision marked.
- **Serving:** latency per adapter vs base model.
- **Cost:** GPU-hours and the free-tier equivalent cost to reach the target loss.

## Evals
- Held-out metric per checkpoint, scored by EvalKit with the same rubric every time.
- A seeded rerun reproduces the final metric within 1 point (prereg).
- The promotion rule is tested with a deliberately bad adapter, which it must block.

## Metrics on the page
Scaling efficiency, tokens per second per GPU, peak memory per GPU, time and GPU-hours to target loss, held-out score vs base model, multi-LoRA latency overhead.

## Open source
Repo: biplob819/train-to-serve (Apache-2.0). `make train GPUS=1|2`, `make eval`, `make serve` reproduce everything on Kaggle. Adapters are not published if the base model's licence forbids it; the training recipe always is.

## Compute
Kaggle 2x T4 only. $0.

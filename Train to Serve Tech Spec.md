# Train to Serve Tech Spec

Companion to the Train to Serve PRD. Repo: biplob819/train-to-serve. Package: `t2s`. Depends on `ibench` (pinned git tag) for the serving benchmark, schemas and site builder.

## 1. Architecture

```
open dataset ──► prep (clean, split, hash, data card) ──► train (1 GPU | 2 GPU DDP) ──► checkpoints + adapters
                                                              │ metrics stream
                                                              ▼
                                                        run registry (SQLite)
                                                              │
                 EvalKit (held-out) ◄────── adapters ─────────┤
                        │                                     ▼
                promotion rule ──► default adapter ──► vLLM multi-LoRA server ──► ibench latency benchmark
                        │                                                              │
                        └──────────────────────────► site builder ◄────────────────────┘
```

## 2. Repo layout
```
src/t2s/
  data.py        # download, clean, split (seeded), hash, write DATA_CARD fields
  train.py       # HF Trainer / accelerate; modes: lora, qlora, full (smallest model only); gpus=1|2
  dist.py        # 2-GPU settings: DDP for N3.1 (D-15); an FSDP2 config is kept, tested on the CPU only
  registry.py    # SQLite: runs, metrics per step, checkpoints, adapter hashes
  evaluate.py    # EvalKit task wrapper; scores base vs each adapter
  promote.py     # pre-registered promotion rule; blocks regressions
  serve.py       # writes the vLLM multi-LoRA launch config; calls ibench for latency
  site.py        # training-specific pages, reusing ibench.site components
configs/
  task.yaml              # dataset, metric, prompt template
  train/{lora,qlora,full}.yaml
  train/lora_2gpu_ddp.yaml  # N3.1's 2-GPU run (D-15); lora_2gpu_fsdp.yaml kept, not run
  serve/multilora.yaml
notebooks/kaggle/        # train_1gpu, train_2gpu, eval, serve_bench
results/, site/, tests/
```

## 3. Data and schemas
- Dataset: one open set with a clear automatic metric and a permissive licence (chosen at M0, recorded in DATA_CARD.md with licence and date).
- **train_runs**: run_id, method, model, gpus, dist_backend, seq_len, micro_batch, grad_accum, lr, seed, data_hash, config_hash, git_sha.
- **train_metrics**: run_id, step, loss, tokens_per_s, samples_per_s, mem_alloc_mb_per_gpu, wall_s.
- **adapters**: adapter_id, run_id, step, sha256, size_mb.
- **quality**: as in ibench (adapter_id instead of run_id), with the base model as a row.
- Serving results reuse ibench's runs / requests / gpu_samples tables.

## 4. CLI and Make targets
- `make prep`, `make train METHOD=lora GPUS=1|2`, `make eval`, `make promote`, `make serve-bench`, `make site`, `make all-local`.

## 5. Method
- Scaling: identical global batch and steps for 1 vs 2 GPUs; efficiency = (throughput_2gpu / throughput_1gpu) / 2. Report memory per GPU and communication share where the profiler gives it.
- LoRA vs QLoRA: same rank, target modules and steps; compare peak memory, throughput and final held-out score.
- Promotion rule (prereg): an adapter becomes default only if it beats the base by the threshold with a CI that excludes zero, and does not regress a guard metric. Tested with a deliberately corrupted adapter.
- Multi-LoRA serving: base alone vs base + 3 adapters under the same ibench workload; report the p50/p95 overhead.

## 6. Dashboard
Pages: Overview, Scaling (1 vs 2 GPUs vs ideal), Runs (loss curves, filters), Quality (per checkpoint, promotion marked), Serving (adapter latency vs base), Cost (GPU-hours to target loss).

## 7. Tests and CI
- Unit: split is deterministic; data hash stable; promotion rule truth table; registry round-trip.
- Smoke (CPU): a 2-step training run on a tiny model (CPU) produces a checkpoint and registry rows.
- Site builds from fixtures. portfolio.yml shape test. CI as in ibench.

## 8. Milestones
- **M0 Scaffold + prereg + dataset choice** (licence checked). *Accept:* prereg committed; DATA_CARD started.
- **M1 CPU smoke pipeline** (prep → 2-step train → eval stub → registry). *Accept:* tests green.
- **M2 1-GPU LoRA baseline** on Kaggle. *Accept:* loss curve and held-out score committed.
- **M3 2-GPU run** (DDP; amended from "FSDP or ZeRO": the owner chose DDP on 2026-12-09 (D-15), answering "DDP only (Recommended)" to "the 1.5B model with LoRA already fits on one T4, so FSDP would mostly measure the overhead of splitting up a model that doesn't need it. Plain DDP (data parallel) measures the best that 2x T4 can do.") with the scaling report. *Accept:* efficiency vs prereg threshold published.
- **M4 QLoRA comparison** (+ full fine-tune of the smallest model if it fits). *Accept:* memory/speed/quality table.
- **M5 Promotion + multi-LoRA serving** benchmarked with ibench. *Accept:* bad adapter blocked; overhead measured.
- **M6 Dashboard + docs + GIF + diagrams.** *Accept:* every number links to results.

## 9. Risks
- T4 has no bf16: train in fp16 with loss scaling; note it.
- 2x T4 over PCIe limits scaling: report it honestly as the finding, not a failure.
- Base-model licence may forbid publishing adapters: publish the recipe and metrics only.

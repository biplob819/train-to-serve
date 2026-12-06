# N2.1: 1-GPU LoRA baseline

## Problem
M2 of the Tech Spec: a LoRA run of the owner's main model (D-2: Qwen2.5-1.5B-Instruct) on one Kaggle T4, with a loss curve and a held-out score committed. It is also the 1-GPU throughput baseline that N3.1's scaling efficiency divides by, and the first measured test of the prereg's promotion rule and 1-point repeatability check. Kaggle time is scarce and GPU runs take turns across the workspace (inference-bench first), so everything up to the measured run is built and tested on CPU, and the owner only presses Run All.

## Scope
Delivers (capability TS-02):
- **Training path** (`t2s train`, configs/train/lora_1gpu.yaml): Qwen2.5-1.5B-Instruct at a pinned Hub revision, LoRA r=16 / alpha 32 / dropout 0.05 on every attention and MLP projection, base weights in float16 with fp16 mixed precision (the T4 has no bf16; LoRA weights kept in fp32 so the gradient scaler can unscale them), attention set explicitly to `sdpa` (no FlashAttention-2 on the T4), gradient checkpointing (non-reentrant), seeded (LoRA init included), cosine schedule with 30 warmup steps, 1,000 steps at micro-batch 8 x accumulation 2 (16,000 examples, about 16% of an epoch), seq_len 512 (in a 20,000-row check, mean 151 tokens; 5 rows are cut and 6 dropped because the prompt alone passes 512).
  - Per run: loss every step in the registry and in `train_metrics.jsonl`; `train_summary.json` with wall time, tokens/s (all non-pad input tokens; steady state after the probe steps too), label tokens/s, samples/s, peak allocated and reserved GPU memory, GPU name and library versions; GPU samples at 1 Hz in ibench's GPU_SAMPLES columns.
  - Checkpoints every 250 steps and the final adapter go outside git (`/kaggle/working/...`); only the adapter's sha256 and size are in results.
  - Guards: a memory probe runs one forward/backward on the longest micro-batch before step 1, so an out-of-memory error shows in the first minute; a non-finite loss aborts the run; after 20 probe steps the projected run time is checked against `time_budget_s` (90 min) and the run aborts before burning the session if it would overrun.
- **Held-out eval** (`t2s generate`, `t2s score`): all 3,579 held-out rows, greedy, the fixed prompt template in configs/task.yaml, for four passes: `base` (the prereg comparison), `run-a`, `run-b` (the seeded rerun), and `base-chat` (the base model with its own chat template; reported, not used by the promotion rule).
  - Engine: vLLM on the T4 (D-9), `dtype=float16`, prefix caching off, `generation_config="vllm"` so the model's sampling defaults (repetition_penalty 1.1, temperature 0.7) never apply, temperature 0, explicit stop ids, prompts passed as token ids. HF `generate` (batched, left-padded, with an explicit greedy GenerationConfig) is the fallback and the path the CPU tests run.
  - The same SQL extraction for every pass: cut at the template's `###`, take a fenced block's content if there is one, strip.
  - Scoring with the N1.1 scorer (exec accuracy, valid-SQL rate, by `sql_task_type`), gold outcomes computed once and shared by every pass; the promotion rule (base vs run-a) with the seeded paired bootstrap; repeatability (run-a vs run-b within 1 point); quality rows with bootstrap CIs in the registry and in ibench's QUALITY columns.
- **N1.1 open items closed:**
  - A gold query that fails or times out at eval time is a recorded exclusion (`gold.json`: id and reason), the same rows for every pass, never a crash.
  - Gold timing distribution (mean, p50/p90/p99/max and the count over 1 s: `timing_ms` and `over_1s`) recorded in `gold.json` on the machine that scores (the Kaggle CPU), and once on the laptop now (results/data/gold_timing_laptop.json). Gold rows over the 2 s limit are the `timeout` entries of `excluded`; `over_half_limit` is the count over half the limit, which equals `over_1s` while the limit is 2 s.
  - End state now compares foreign keys (`pragma_foreign_key_list`) and CHECK constraints (extracted from the table SQL, normalised). No held-out gold row declares either today, but 15 training rows do, so a tuned model can emit them.
- **Measured-run guard:** a non-simulated config refuses to train, generate or score unless docs/prereg.md has no unfilled slot and the prepared data hash and eval count equal the committed manifest (results/data/gretel_manifest.json). On Kaggle, prep pins the eval rows to the committed manifest's ids (`--eval-ids-from`), so a different SQLite version cannot change the held-out set; gold rows that then fail on Kaggle's SQLite become recorded exclusions.
- **Results bundle** (`t2s bundle`): zips results/n21 and refuses if any weight file is inside.
- **Kaggle notebook** notebooks/kaggle/n21_lora_1gpu.ipynb, pinned to tag `t2s-n21-v1` (created by the caller at the pre-run review).
- **Contract proof:** tests/test_n21_baseline_run.py skips until a non-simulated results/n21 is committed, then checks it with `t2s.baseline.check_results` (recomputes scores, promotion and repeatability from the committed per-row flags) plus the real-run facts (T4, D-2 model, 3,579 rows, data hash, compute-log names the run ids).

Does not deliver: the 2-GPU run (N3.1), QLoRA (N4.1), serving or the ibench pin and pandera validation (N5.1, D-5), per-checkpoint quality curves (later, the checkpoints are kept), the EvalKit wrapper (the scorer keeps its own version string, now `t2s-eval-2`).

## Per-row metrics: timeouts, errors and retries (L-15)
Every per-row metric says what it does when a row's SQL times out, errors, comes back empty or cut off, or is attempted again. Pinned by `tests/test_n21_claims.py` and `tests/test_n21_scoring.py`.
- **`correct` and `valid` (the exec accuracy and valid-SQL rate)** are 0 or 1 per row, over the rows that are not excluded.
  - A **gold** SQL that fails or hits the sandbox limits at eval time is an **excluded** row, with its reason (`timeout` or `error`). It is excluded for every pass alike, counted in `n_excluded`, and left out of both rates and of the promotion rule.
  - A **prediction** that times out in the sandbox (2 s wall clock or the step budget), errors, or is empty is **not excluded**: `correct` is 0. `valid` is 0 when it does not compile against the row's schema (an error or an empty output), and 1 when it compiles but times out when run, because validity compiles and never runs.
  - A prediction that was **cut off** at `max_new_tokens` (`finish_reason: length` in generations.jsonl) goes through the same extraction and scoring as any other output, as written. It is never excluded and never retried; `finish_reason` and `n_tokens` are kept per row so the cut-off rows can be counted.
- **Retries:** none. Every pass generates each row once. `run-b` is a separate seeded rerun, scored on its own and compared with `run-a` only by the repeatability check (a per-row `identical_predictions` share plus the 1-point accuracy difference); its rows are never merged or averaged into `run-a`. A training run that is started again is a new run id in the append-only registry, never a resume of an old one.
- **`loss` per step** is logged only when finite; a non-finite loss aborts the run (no summary is written). **`tokens_per_s`, `samples_per_s` and the steady-state rate** describe a finished run; a run stopped by the time-budget guard raises and writes no summary. **GPU samples** keep a failed or `[N/A]` reading as null and skip a failed poll, so a gap never becomes a made-up number.
- **Row exclusions never differ between passes:** the exclusion rows must equal base's in every pass (`check_results`).

## Kaggle budget (one session, GPU T4 x2, one GPU used)
| Step | Budget | Expected |
| --- | --- | --- |
| Clone, install t2s, vLLM venv | 20 min | 8-12 min |
| vLLM smoke (4 base prompts; zero and random adapter LoRA requests) | 10 min | 2-3 min |
| Prep (download, pin eval ids, hash check) | 15 min | 3-5 min |
| Train run-a (1,000 steps) | 100 min (in-run guard at 90) | 45-70 min |
| Train run-b (same seed) | 100 min (in-run guard at 90) | 45-70 min |
| Generate 4 passes x 3,579 rows (vLLM) | 45 min | 10-20 min |
| Score, promotion, gold timing | 20 min | 3-8 min |
| Session record and zips | 5 min | 1 min |
| **Total** | **5.3 h cap** | **about 2.5-3.2 GPU hours** |

Throughput estimate behind the training rows: about 151 non-pad tokens per example, so 2.4M tokens per run; at 800-1,200 tokens/s on a T4 with gradient checkpointing that is 35-50 min, plus padding. The in-run guard turns a bad estimate into a 5-minute abort rather than a lost session. If vLLM fails to install or its smoke fails, the notebook stops before any training (pre-run review): HF generate would take about 5 h for four passes, far over the 45-minute step. A failed measured step still produces session.json (with `failed_step`) and the results zip.

The seeded rerun (run-b) runs in the same session on the same GPU, sequentially, so the throughput numbers are not affected by a second job.

## Design notes
- Every step is a subprocess (`python -m t2s ...`), so training's GPU memory is fully released before vLLM starts; `CUDA_VISIBLE_DEVICES=0` everywhere so the HF Trainer never wraps the model in DataParallel over the second T4.
- vLLM lives in its own venv (inference-bench's pattern and its CUDA-version selection) with t2s installed `--no-deps`; training uses Kaggle's own CUDA torch (D-3, docs/kaggle.md).
- One vLLM engine (`enable_lora=True`, `max_lora_rank=16`) serves all four passes; adapters go in as `LoRARequest`s.
- GPU sampling uses a small nvidia-smi poller in t2s writing ibench's GPU_SAMPLES columns, because ibench is pinned at N5.1 (D-5); N5.1 swaps it for `ibench.gpu` and validates the exports with ibench's schemas.

Rejected alternatives: HF generate as the main eval engine (about 5 h for four passes on a T4); running run-b on the second T4 in parallel (saves about an hour but contaminates the 1-GPU throughput baseline); bf16 (not on the T4); a separate session for the rerun (costs a second model download and install, and same-session reruns are what the prereg asks for).

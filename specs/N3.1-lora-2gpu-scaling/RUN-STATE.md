# N3.1 run state

**Now:** the node is closed: the fresh verifier passed and TS-03 is green. Before that, the measured run is landed in results/n31 by `t2s land --node N3.1`, with every landing check passing (tag `t2s-n31-v1` at 342ef01, prereg sha256 cbdf5388…, data hash, both summaries, the GPU samples from each GPU, the registry, dist_check.json, and scaling.json recomputed). The run: Kaggle free tier, kernel biplob819/train-to-serve-n31-lora-2gpu version 1, pushed 2026-12-10T03:35:35Z, 1.685 session hours on 2x T4. Results below. TS-03's contract proof now passes on the committed files. The row stays `building` until a fresh verifier pass.

## Result (published as preregistered)
- **Scaling efficiency (TS-03; the prereg's threshold, applied as D-15 says): PASS.** Steady-state E = R_2 / (2 x R_1) = 1,129.93 / (2 x 665.23) = **0.849** against the threshold of at least 0.70. Over the whole run (warm-up included), E is 0.851. `comparable: true` with no problems: same global batch (16), same 1,000 steps and 25-step probe, and an identical non-pad and padded token count at every one of the 1,000 steps (2,413,044 non-pad tokens in each run).

| | run-2gpu (DDP, 2x T4) | run-1gpu (1x T4) |
| --- | --- | --- |
| run id | 20261210T033926-0ea91e41 | 20261210T041612-2ebf1fba |
| micro-batch x accumulation x GPUs | 8 x 1 x 2 | 8 x 2 x 1 |
| steady non-pad tokens/s (steps 26-1,000) | 1,129.93 | 665.23 |
| whole-run non-pad tokens/s | 1,131.21 | 664.57 |
| steady padded tokens/s | 1,893.53 | 1,114.80 |
| samples/s | 7.50 | 4.41 |
| steady s/step | 2.136 | 3.628 |
| training wall time | 2,133 s (35.6 min) | 3,631 s (60.5 min) |
| device-hours (wall x GPUs) | 1.19 | 1.01 |
| peak allocated per GPU (MB) | 10,730 / 10,730 | 10,730 |
| peak reserved per GPU (MB) | 13,572 / 13,628 | 13,946 |
| memory probe peak (MB) | 10,507 on each rank | 10,507 |
| time to target loss (trailing 50-step mean at or below 0.2125; reported, not judged) | step 623, 1,324 s, 0.74 device-h | step 623, 2,261 s, 0.63 device-h |
| final 50-step mean loss | 0.2025 | 0.2024 |

- **What 2 GPUs bought:** 1.70x the 1-GPU rate, so 1.71x faster in wall time to the target loss, for 17% more device-hours (1.19 against 1.01 for the 1,000 steps; 0.74 against 0.63 to the target).
- **dist-check (before training):** NCCL 2.28.9, P2P access between the two T4s true, DDP wrapper on both ranks, and the LoRA weights bit-identical after 2 steps. An all-reduce of the run's 18,464,768 fp32 LoRA gradients (73.9 MB) took a median 18.3 ms (bus bandwidth 4.04 GB/s). Even with no overlap, that alone would allow E up to 0.990. The measured 0.849 suggests that most of the loss is elsewhere, not in the gradient sync: the all-reduce was timed alone in the dist-check, not during training, and no profiler ran. Which part was not measured.
- **Cross-session check (reported, not judged):** R_1 = 665.23 against N2.1 run-a's 659.82 (20261209T074609-54498612), a ratio of 1.008. N2.1 counted at the collator, and run-a ran without `OMP_NUM_THREADS=1`.
- **Every rank** recorded `omp_num_threads` "1" and one torch thread. Session: pid_max 4194304, kernel torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, torchao 0.10.0 removed. Step minutes: setup 0.91, dist-check 0.45, prep 0.61, train-2gpu 37.26, train-1gpu 61.68, scaling 0.14.
- **Adapters (weights, never in git):** n31_adapters.zip, sha256 946fc2bc12ff96c0c2888e9309262278f1cb010c55d066eb2cf9a71839c4b144, kept outside the repo as N2.1's were. Adapter sha256: run-2gpu f5e2d0ef…22d8e, run-1gpu ec221bb9…80eb5 (in full in the summaries and the landing report). The 2-GPU adapter is not evaluated in N3.1 (D-15, OD-7 a); it is kept for N5.1.
- **Limits:**
  - one run of each (D-15, OD-6 a), so there is no spread;
  - one GPU type: 2x T4 on PCIe with no NVLink, on one Kaggle host;
  - one model (Qwen2.5-1.5B-Instruct at 989aa798), with LoRA only;
  - DDP only (D-15): FSDP and ZeRO were not run;
  - the steady window (steps 26 to 1,000) includes the checkpoint saves at steps 250, 500, 750 and 1,000 in both runs, as in N2.1. The window ends when `trainer.train()` returns (src/t2s/train.py), about 0.5 s after step 1,000 is logged, so the step-1,000 save is inside it; the effect on E is about 0.0001;
  - `results/n31/session.json` records `"cpu": "1 vCPU"`, which is wrong: the notebook's `nproc` probe ran after it set `OMP_NUM_THREADS=1`, and GNU `nproc` follows that variable. The host had 4 vCPUs (CPU affinity 0-3 in `gpu_topology`, as in N2.1's session.json). No result uses the field; the landed file is kept as it came, and later notebooks probe with `os.cpu_count()` (L-21);
  - the losses do not match bit for bit: the per-step mean difference is 0.00098, the largest is 0.035, and 2 of 1,000 steps are identical. LoRA dropout is the main cause (spec.md, "For the write-up"). Comparability rests on the identical per-step tokens.
- **Saved output (L-20 check):** `kaggle kernels files biplob819/train-to-serve-n31-lora-2gpu` returned 88 files over 5 pages (page size 20; every page token followed, and each decoded to a path under `output/n31/`). Every entry is accounted for:
  - 76 checkpoint files: 4 checkpoints of 9 files for run-1gpu, 4 of 10 for run-2gpu;
  - 4 dist-check files (a tiny adapter and its registry);
  - 6 adapter files, 3 per run;
  - n31_adapters.zip and n31_results.zip.

  There is no `.git` and no `train-to-serve/`. The API lists base names without folders, so the folder of each file comes from the page tokens and the counts.


## History
- 2026-12-09: node started from main at db2f082 (N2.1 green). CPU experiments on Kaggle's library versions (scratch venv: python 3.13, torch 2.11.0, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0) and on this suite's (spec.md, "DDP, FSDP..."): 2 gloo processes with accumulation 1 and 1 process with accumulation 2 consume the same micro-batches and log bit-identical losses inside an epoch; the Trainer ignores an FSDP config on this CPU and wraps DDP silently; FSDP2 `fully_shard` with a CPU mesh runs a frozen fp16 base with fp32 LoRA.
- 2026-12-09: tests first. The N3.1 tests run against d02f24f (before any code) gave 6 collection errors (ImportError, AttributeError), and the collectable tests gave 145 failed, 442 passed.
- 2026-12-09: built on the CPU, with no Kaggle, no tag, no push and no weights. Commits:
  - e999c58: the 2-process launch (`t2s launch`, torchrun standalone, gloo on the CPU), per-rank train records and GPU sampling, `t2s dist-check`, `t2s scaling-report`, and the prereg amendment guard;
  - e5447ef: the Kaggle notebook `notebooks/kaggle/n31_lora_2gpu.ipynb` (2 x T4, built from N2.1's with every fix kept) and `t2s land --node N3.1`;
  - 2a57428: the single-key break check `harness/mutate_n31.py`, with 123 breaks;
  - fcb2717: the tests the first break pass showed were weak, tightened.
- 2026-12-09: break passes, run in scratch copies of the tracked tree:
  - first pass: 75 caught, 48 survived, 0 errors, 0 timeouts. Every survivor was a weak test, and each one was fixed.
  - the 48 survivors re-run: 48 of 48 caught.
  - final full pass at fcb2717: 123 of 123 caught, 0 survived, 0 errors, 0 timeouts.
  - The logs are in the session scratchpad (`ts-n31/mut-run-1.log`, `ts-n31/mut2`, `ts-n31/mut-final.log`).
- 2026-12-09: the suite gave 1246 passed, 1 skipped in about 99 s, and ruff passed. TS-03 stays building: its contract proof needs the measured run.
- 2026-12-09: the owner answered OD-1 to OD-10 at about 15:45Z with the recommended option of each (D-15, the questions and answers word for word). The amendment is filled in docs/prereg.md and docs/prereg-n31-draft.md is removed. The PRD, the Tech Spec, the graph and the TS-03 row are amended to DDP, quoting the answer, and D-2 is amended for N3.1. From the pre-run list: the dist-check now has its own 120 s NCCL timeout (`distcheck.CHECK_TIMEOUT_S`), well inside its 10-minute budget, and a test plus a 124th break cover it. The guard tests check refusals against a prereg without the amendment; the guards resolve the root at call time for this. Full break pass after these edits: 124 of 124 caught, 0 survived, 0 errors, 0 timeouts (log `ts-n31/mut-od2.log` in the session scratchpad).
- 2026-12-09: the pre-run review of `t2s-n31-v1` (3a44126) came back NOT READY.
  - B1: `run()`'s `os.killpg` did not reach torchrun's workers, because torch 2.11 starts them with `start_new_session=True`. They held the pipe, so a hung step would have blocked the notebook until Kaggle's 12-hour limit (L-19).
  - M1: the clone was inside `/kaggle/working` (L-20).
  - Minors 2, 3 and 5 were taken. Minors 1, 6 and 7 are written into spec.md ("For the write-up").
  - The pushes were reviewed against `git reflog show refs/remotes/origin/main`, and the owner's standing go of about 15:35Z is recorded (D-16).
  - Tests first: 19 new or changed cases fail on 3a44126. That is 13 in tests/test_n31_notebook.py (the 4 hung-torchrun cases took about 46 s, waiting on the workers; both orphan cases blocked 45 s; the clone was saved with its .git; no prereg sha check; no OMP setting), 4 in tests/test_n31_land.py, 1 in tests/test_n31_dist.py and 1 in tests/test_n31_pipeline.py. Logs: `ts-n31/rev-tests-first.log` and `ts-n31/rev-tests-first-2.log` in the session scratchpad.
  - 11 new breaks (`N-scan-tree`, `N-signal-every-process`, `N-pipe-wait-bounded`, `N-overrun-raises`, `N-clone-outside`, `N-prereg-sha`, `N-omp-one`, `L-omp-num-threads`, `T-omp-recorded`, `DC-lora-before-pg`, and the earlier `D-dist-check-timeout`). A first form of the kill break, which removed `_stop`'s SIGKILL, survived: `run()`'s final kill covers the same processes by design. It was replaced by a break that reproduces the reviewed bug.
  - Suite: 1266 passed, 1 skipped in 143 s. Ruff passed.
  - Full break pass after the fixes: 134 of 134 caught, 0 survived, 0 errors, 0 timeouts. Log: `ts-n31/mut-rev-full.log` in the session scratchpad.
- 2026-12-09: the re-check of 2d073fe came back READY, with one new minor. `run()`'s list holds hundreds of short-lived PIDs, and a PID that wrapped could have pointed the cleanup at the kernel or an unrelated group. The fix:
  - processes are known by PID and start time (psutil's create time, or ps's lstart), and only a process that is still that same one is signalled;
  - the kernel's PID and group are never signalled;
  - session.json records `pid_max`.
  - Minor 6 in spec.md is reworded: LoRA dropout is the main cause of the loss differences. The 1-GPU run's `OMP_NUM_THREADS=1`, which N2.1's run-a did not have, is noted.
  - Tests first: 6 cases fail on 2d073fe (log `ts-n31/pid-tests-first.log`).
  - 3 new breaks. The full pass caught 137 of 137, with 0 survived, 0 errors and 0 timeouts (log `ts-n31/mut-pid-full.log`).
  - The suite gave 1271 passed, 1 skipped in 147 s, and ruff passed.
  - The local tag was moved again. The re-check of 342ef01 came back READY (2026-12-10T03:32Z), and main and the tag `t2s-n31-v1` (342ef01) were pushed to origin at 03:35Z under the owner's standing go for pushes after a READY review (D-16).
- 2026-12-10: the measured run. Kernel biplob819/train-to-serve-n31-lora-2gpu version 1, pushed 2026-12-10T03:35:35Z from tag `t2s-n31-v1` (342ef01) with the notebook byte-identical to the tag, COMPLETE by 05:21Z: session_hours 1.685, failed_step null. The kernel log has no failure line. Landed with `t2s land --node N3.1`: PASS, full run, every check passing. The contract proof passes on the committed results. Result above.
- 2026-12-10: the fresh verifier's pass on 7b2bd0a: PASS. It recomputed E = 0.8493 from the raw step files, matched every figure, and confirmed the prereg sha256, the tag provenance and the hygiene checks. Its four minors are fixed in the records: the all-reduce sentence says "suggests", the steady window's limit names the step-1,000 save, the wrong `cpu` field in session.json is noted (L-21), and the push of 342ef01 is recorded. TS-03 is green.

# N3.1 run state

**Now:** the fixes from the pre-run review of `t2s-n31-v1` (NOT READY: B1, M1 and minors 2, 3 and 5) are built. The re-check came back READY; its one new minor (PID identity) is fixed, and the local tag `t2s-n31-v1` has been moved to that commit. It was never pushed. Next: once the review confirms this commit, D-16's standing go covers pushing main and the tag, then one saved Kaggle version (Save Version → Save & Run All). No Kaggle time spent.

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
  - The local tag was moved again; it was never pushed.

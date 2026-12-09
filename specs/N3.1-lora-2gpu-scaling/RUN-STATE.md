# N3.1 run state

**Now:** built on the CPU (all 123 breaks caught; the suite is green), waiting for the owner's answers to OD-1 to OD-10 (spec.md, "Open owner decisions"). The prereg amendment is a draft (docs/prereg-n31-draft.md, every slot `OWNER TO SET`), so every measured N3.1 command refuses. After the answers: the amendment goes into docs/prereg.md, then the pre-run review (L-9), the tag `t2s-n31-v1`, and one saved Kaggle version (Save Version → Save & Run All). No Kaggle time spent, no tag, no push.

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

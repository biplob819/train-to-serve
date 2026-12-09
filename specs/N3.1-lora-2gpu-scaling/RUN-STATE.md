# N3.1 run state

**Now:** built on the CPU, waiting for the owner's answers to OD-1 to OD-10 (spec.md, "Open owner decisions"). The prereg amendment is a draft (docs/prereg-n31-draft.md, every slot `OWNER TO SET`), so every measured N3.1 command refuses. After the answers: the amendment goes into docs/prereg.md, then the pre-run review (L-9), the tag `t2s-n31-v1`, and one saved Kaggle version (Save Version → Save & Run All). No Kaggle time spent, no tag, no push.

## History
- 2026-12-09: node started from main at db2f082 (N2.1 green). CPU experiments on Kaggle's library versions (scratch venv: python 3.13, torch 2.11.0, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0) and on this suite's (spec.md, "DDP, FSDP..."): 2 gloo processes with accumulation 1 and 1 process with accumulation 2 consume the same micro-batches and log bit-identical losses inside an epoch; the Trainer ignores an FSDP config on this CPU and wraps DDP silently; FSDP2 `fully_shard` with a CPU mesh runs a frozen fp16 base with fp32 LoRA.

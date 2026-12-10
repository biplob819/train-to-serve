# Compute log

Every GPU session, free or paid.

| Date | Provider | GPU | Hours | Cost (USD) | What ran | Run IDs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-09 | Kaggle (free tier) | T4 (1 of 2 GPUs used) | about 0.17 (kernel push 06:25Z to finish about 06:35Z; session.json: 0.113) | 0 | N2.1 LoRA baseline, attempt 1: FAILED at train-run-a after 0.26 min, `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` (peft 0.21.2 `get_peft_model`, Kaggle's preinstalled torchao); setup, the vLLM smoke and prep passed. Kernel biplob819/train-to-serve-n21-lora-1gpu version 1, tag t2s-n21-v2. Logged, not landed (D-12) | none (no run finished) |
| 2026-12-09 | Kaggle (free tier) | Tesla T4 (1 of 2 GPUs used) | 2.46 | 0 | N2.1 1-GPU LoRA baseline, attempt 2: run-a, run-b and a vLLM eval of 4 passes (tag t2s-n21-v3, kernel version 2); promotion PASS (run-a vs base exec acc +8.02 pp, 95% CI 6.71-9.36; valid-SQL rate up 0.78 pp); repeatability within 1 pp (0.08 pp) | 20261209T074609-54498612, 20261209T084811-9d5ee869 |
| 2026-12-10 | Kaggle (free tier) | 2 x Tesla T4 (both used) | 1.685 | 0 | N3.1 2-GPU LoRA scaling (DDP), kernel biplob819/train-to-serve-n31-lora-2gpu version 1, tag t2s-n31-v1 (342ef01): scaling efficiency 0.849 steady state (0.851 whole run), PASS against the prereg's 0.70; device-hours: run-2gpu 1.19 (2 GPUs), run-1gpu 1.01, 2.19 in all | 20261210T033926-0ea91e41, 20261210T041612-2ebf1fba |

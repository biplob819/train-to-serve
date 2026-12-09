# Compute log

Every GPU session, free or paid.

| Date | Provider | GPU | Hours | Cost (USD) | What ran | Run IDs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-09 | Kaggle (free tier) | T4 (1 of 2 GPUs used) | about 0.17 (kernel push 06:25Z to finish about 06:35Z; session.json: 0.113) | 0 | N2.1 LoRA baseline, attempt 1: FAILED at train-run-a after 0.26 min, `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` (peft 0.21.2 `get_peft_model`, Kaggle's preinstalled torchao); setup, the vLLM smoke and prep passed. Kernel biplob819/train-to-serve-n21-lora-1gpu version 1, tag t2s-n21-v2. Logged, not landed (D-12) | none (no run finished) |

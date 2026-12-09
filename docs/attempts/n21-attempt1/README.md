# N2.1 attempt 1 (failed, not landed)

Kaggle kernel biplob819/train-to-serve-n21-lora-1gpu, version 1, tag `t2s-n21-v2`, 2026-12-09 (free tier, T4). It failed at `train-run-a` after 0.26 min: Kaggle's preinstalled torchao 0.10.0 made peft 0.21.2's `get_peft_model` raise "only versions above 0.16.0 are supported". Setup, the vLLM smoke and prep passed.

These are the attempt's own records from its output zip (sha256 1c5c0381c7c5…f911d): `session.json` (failed_step, error tail, versions), `smoke.json` (the vLLM smoke report) and both pip freezes. There is no measured result. It is logged in docs/compute-log.md and not landed under results/ (D-12). The fix is in tag `t2s-n21-v3` (lesson L-17).

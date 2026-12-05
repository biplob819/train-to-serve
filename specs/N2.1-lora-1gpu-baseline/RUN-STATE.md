# N2.1 run state

**Now:** built up to the measured run; TS-02 stays `building`. Its contract proof skips until the owner's Kaggle run is committed. Next: the pre-run review (L-9), then tag `t2s-n21-v1`, then the owner's Run All (after inference-bench's Kaggle run), then results committed and the verifier.

## History
- 2026-12-06: spec written; node started (GO, baseline 2fa0289).
- 2026-12-06: tests first (CPU, no network; a tiny HF-format Qwen2 model and BPE tokenizer built locally), then `t2s.generate`, `t2s.gpu`, `t2s.guards`, `t2s.baseline`, train/evaluate/sqlrun/data/cli changes, configs/train/lora_1gpu.yaml, the Kaggle notebook, Makefile targets. D-9.
- 2026-12-06: real-data checks on the laptop: prep re-run offline from the cached dataset gives data hash b2015433… both with the filter (same drop counts, same trivial baselines) and pinned to the committed manifest; gold scored against itself with the new end state: 100.0 / 100.0 on 3,579 rows, no exclusions; Qwen tokenizer (revision 989aa798, tokenizer files only): stop ids 151643 and 151645, longest held-out prompt 422 tokens raw and 451 with the chat template (max_model_len 1024).
- 2026-12-06: gold timing on the laptop (Apple M3 Max, SQLite 3.50.4): mean 0.20 ms, p50 0.17, p90 0.23, p99 0.38, max 71 ms; none over 1 s (limit 2 s). The Kaggle CPU number comes from the run (results/n21/gold.json).

- 2026-12-06: mutation checks (L-10, from scratchpad/ts-n21/): 38 mutations of guards, CLI wiring, pinned prep, scoring, promotion, repeatability, check_results, gold exclusions, FK/CHECK, vLLM and HF decoding settings, and training settings. The first full pass caught 30 of 38. Six misses were real test gaps: the promotion seed, exec accuracy computed from the valid flags, the GPU-column and simulated-flag checks (masked by other checks), a degenerate tiny model that hid padding mistakes (its init was widened, outputs now differ by prompt, and the passed mask is checked), and the attention setting (the default equalled it). All six now fail a test. Final: 36 of 38 caught, 9 by a cited proof. Two survivors are equivalent on this stack: leaving `repetition_penalty` unset in the explicit greedy config (the model's config is replaced, and the default is 1.0), and dropping the explicit fp32 cast of the LoRA weights (PEFT's `autocast_adapter_dtype` casts them already; the dtype test still asserts fp32).
- 2026-12-06: incident, L-11. In the first mutation pass, the mutation that removed `t2s train`'s guard call let the safety test load Qwen2.5-1.5B from the Hub: the 3.1 GB weights were downloaded and the suite hung. The script sat in the shared scratchpad root, and another node's builder ran it by mistake, so two copies edited the same files at once. Killing the hung runs left that mutation applied. Fixed: the weights were deleted from the HF cache (tokenizer and config files kept), the guard call restored, every mutation site checked back to its original text, the safety test now stubs model loading (a broken guard fails in 3 s, offline), and the runner moved to scratchpad/ts-n21/ with a lock, a SIGTERM restore, a process-group timeout and HF offline mode.

## For the pre-run review (L-9): what CPU tests cannot show
- vLLM on a T4 (sm75): that the chosen build starts, that its LoRA kernels run in float16, and that `generation_config="vllm"`, `tokenizer_revision` and `enable_prefix_caching=False` are accepted by that version. inference-bench's run, which goes first, answers the first.
- Kaggle's transformers version: at least 4.56 (asserted in the notebook); `gradient_checkpointing` is deprecated in transformers 5 (still works), so check the name on Kaggle's version.
- Peak memory on the longest micro-batch (8 x 512 tokens; logits in fp32 are about 2.5 GB): the memory probe measures it in the first minute.
- Training throughput: the guard stops a run projected over 90 minutes after 20 steps; the spec's estimate is 45-70 minutes per run.
- That `datasets` on Kaggle loads the pinned dataset revision, and Kaggle's SQLite build (recorded in session.json).

## Open questions for the owner
- See the hand-off report.

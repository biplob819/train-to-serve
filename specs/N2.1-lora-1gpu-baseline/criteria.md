# N2.1 acceptance criteria

- TS-02: A 1-GPU LoRA run of Qwen2.5-1.5B-Instruct (D-2) on a Kaggle T4, FP16 with sdpa attention and gradient checkpointing, seeded, is committed under results/n21 with its loss curve (every step), wall time, tokens/s, peak GPU memory and 1 Hz GPU samples; a seeded rerun with the same config; and held-out scores on all 3,579 rows for the base model and both adapters (greedy, fixed template), by query type, with the promotion rule's decision and the repeatability check recomputable from the committed per-row flags. Gold rows that fail or time out at eval time are recorded exclusions shared by every pass. Results are published whether they pass or fail. Proofs:
  - logical: the whole N2.1 pipeline (train twice, generate four passes, score, promote, bundle) runs on CPU with a tiny local HF-format model and its output passes `check_results`; tampering with any committed number makes `check_results` fail.
  - contract: the committed Kaggle results pass `check_results` and the real-run facts (skips until they are committed, so the row cannot go green before the run).
  - safety: a measured config refuses to run on an unfilled prereg or on data that does not match the committed manifest, and the results bundle refuses weight files.
- vLLM eval engine settings are set explicitly (dtype, prefix caching, generation config, temperature, repetition penalty, stop ids), checked against a fake engine (L-9).
- The N1.1 open items are closed: gold failure or timeout is an exclusion; gold timing is recorded; FK and CHECK constraints are part of the end state.
- The whole test suite stays under 3 minutes on a laptop CPU; every W0.1 and N1.1 test still passes.

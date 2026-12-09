# N2.1 tasks

1. Spec, criteria, tasks, RUN-STATE; `node_start.py N2.1 --mark-building` says GO.
2. Failing tests first (CPU, no network): constraint end state, gold exclusions and timing, SQL extraction, batched HF generation, vLLM settings on a fake engine, training config (fp16, sdpa, checkpointing, seed, guards), GPU sampler columns, measured-run guard, bundle, the end-to-end CPU pipeline with `check_results` and its tamper cases, and the skip-until-results contract test.
3. Build: sqlrun/evaluate changes, `t2s.generate`, `t2s.gpu`, `t2s.guards`, `t2s.baseline`, train.py changes, CLI (`prep --eval-ids-from`, `train`, `generate`, `score`, `bundle`, `gold-timing`), configs/train/lora_1gpu.yaml, Makefile targets.
4. Kaggle notebook pinned to tag `t2s-n21-v1`, with per-step budgets.
5. Laptop gold timing; re-run real prep to confirm the data hash is unchanged.
6. Mutation checks (L-10: no bytecode, caches cleared) on the CPU-testable proofs.
7. Decisions (D-9), changelog `[N2.1]`, RUN-STATE, TS-02 proof cell (row stays `building`).
8. `node_converge.py N2.1`; commit locally. Then the pre-run review (L-9), the tag, a saved Kaggle version (Save & Run All), results committed, verifier.
9. Results-landing tool `t2s land` (D-10) for the owner's Kaggle zip: tests first with made-up fixture zips, mutation checks, `make land`. Never commits, never changes catalog status, never pushes.
10. Pre-run review 2 fixes for tag `t2s-n21-v2` (tests first, tests/test_n21_review2.py): budgets and the warm-up-free budget guard, a record and a zip for every failed step, per-pass generation writes, the smoke report inside the results, the contract test failing on a committed failed run, per-row `pred_error`, validity budgets, end-state float rounding, prereg provenance, eval passes tied to their adapters, single-key mutation checks, the owner's D-11. No tag, no push.
11. Kaggle attempt 1 (tag `t2s-n21-v2`) failed at train-run-a (Kaggle's torchao 0.10.0 under peft 0.21.2): logged (compute-log, RUN-STATE, D-12), not landed. Fixes for tag `t2s-n21-v3`, tests first (tests/test_n21_attempt1.py): torchao removed in setup and `t2s peft-check` in both environments; pre-run review 3's minors; D-10 amended; L-17. Tag created locally, not pushed.

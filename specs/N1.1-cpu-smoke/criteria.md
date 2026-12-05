# N1.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- TS-01: The CPU smoke pipeline runs end to end with no network: prep (from a committed, hand-written fixture) filters the eval set to rows whose `sql_context` and gold SQL execute in SQLite, makes a deterministic seeded split and a stable data hash; a 2-step LoRA run on a tiny, locally built, randomly initialised causal LM (CPU, fp32) writes an adapter checkpoint and registry rows; the eval stub scores execution accuracy and valid-SQL rate; the promotion rule (gain of at least 5 points, 95% paired bootstrap CI excluding zero, valid-SQL drop of at most 2 points, seeded) passes a hand-made truth table; the run registry is append-only and round-trips run_id, config hash, data hash, git sha, metrics and `simulated`. Proofs:
  - logical: the end-to-end smoke test (prep → train → registry → eval).
  - contract: the promotion rule truth table, pinned to the prereg wording and thresholds.
  - safety: predicted SQL cannot write files (ATTACH denied) or hang the eval (runaway query aborted).
- The whole test suite stays under 3 minutes on a laptop CPU, and every W0.1 test still passes.

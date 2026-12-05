# N1.1: CPU smoke pipeline

## Problem
The GPU nodes (N2.1 onwards) spend scarce free-tier hours. If data prep, training, scoring, the promotion rule or the run registry is wrong, that only shows after the hours are gone. Every piece of the pipeline has to run, and be tested, on a laptop CPU first.

## Scope
Delivers (capability TS-01):
- `t2s.data`: load gretelai/synthetic_text_to_sql (real loader, network) or a local JSONL file (tests); filter the eval set to rows whose `sql_context` and gold SQL execute in SQLite; seeded train/val split; stable data hash; a manifest of counts and hashes.
- `t2s.train`: a LoRA run with the HF Trainer on any causal LM. The smoke config builds a tiny, randomly initialised Qwen2-architecture model and a byte tokenizer locally (no download), and runs 2 steps on CPU in fp32. It saves the adapter and writes registry rows.
- `t2s.evaluate`: execution-accuracy scorer (predicted vs gold SQL, run in a sandboxed in-memory SQLite) and valid-SQL rate; a greedy-generation stub that scores a model on eval rows.
- `t2s.promote`: the pre-registered promotion rule as a pure truth-table function plus a seeded paired bootstrap.
- `t2s.registry`: append-only SQLite registry (train_runs, train_metrics, adapters, quality) with config hash, data hash, git sha, metrics and `simulated`.
- `python -m t2s` CLI and `make prep`, `make smoke`, `make test`, `make lint`.

Does not deliver: any measured run, GPU code, the 2-GPU modes (dist.py), QLoRA, serving, the site, or the real EvalKit wrapper. `make train/eval/promote/serve-bench/site` arrive with the nodes that need them.

## Design
- **Eval filter:** each row's `sql_context` runs as a script in a fresh in-memory SQLite database, then the gold SQL runs on it; a row is kept only if both succeed (D-2), a query row is dropped when its gold result is empty or all NULL (D-7), and a non-query row when its gold leaves the database unchanged (D-8). The dataset revision is pinned in configs/task.yaml.
- **Execution accuracy:** prediction and gold each run on their own fresh copy of the row's database. Correct when the returned rows match (as a multiset, or in order when the gold SQL has ORDER BY) and the end state matches (every schema object, and every table's and view's columns and rows), so data-changing and data-definition gold SQL is scored too. See D-4.
- **Valid SQL:** every statement of the output compiles (SQLite prepare, via EXPLAIN) against the row's schema as the earlier statements left it. See D-4.
- **Untrusted SQL:** model output is untrusted. Execution uses an allow-list authorizer (reads, writes and schema changes on the row's own database only), an attached-database limit of 0, caps on value size, LIKE/GLOB pattern length, pages, SQLite heap and fetched rows and bytes, and a wall-clock deadline plus a VM-step budget, so a prediction cannot write files, exhaust memory or hang the eval (D-4).
- **Split:** rows are sorted by id, then shuffled with `random.Random(seed)`, so the split does not depend on input order.
- **Data hash:** sha256 over canonical JSON (sorted keys) of each split in split order.
- **Promotion:** `decide(gain, ci_low, ci_high, valid_drop)` is the prereg rule on numbers; `evaluate_promotion(...)` computes those numbers from paired per-example results with a seeded percentile bootstrap.
- **Registry:** SQLite, append-only enforced by triggers that abort UPDATE, DELETE and any INSERT on an existing key (so REPLACE and UPSERT fail); the quality table carries ibench's QUALITY columns. `simulated` is NOT NULL with no default, so every writer states it. Smoke runs are recorded with `simulated = 1`.

Rejected alternatives: a hand-written torch loop for the smoke (the GPU nodes need the Trainer path, so the smoke should exercise it); downloading a small real checkpoint for the smoke (needs the network in CI and is slower); a JSON registry (the Tech Spec names SQLite).

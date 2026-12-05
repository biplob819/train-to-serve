# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## D-2: Data choice, held-out metric and promotion rule (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** the owner, each item chosen in session on 2026-12-05 from a shortlist with licences checked that day

**Decision:**
- Dataset: gretelai/synthetic_text_to_sql (Apache-2.0).
- Base models: Qwen2.5-1.5B-Instruct as the main model, and Qwen2.5-0.5B-Instruct for scaling runs and the full fine-tune (both Apache-2.0).
- Held-out metric: execution accuracy on the test split, filtered to rows whose gold SQL runs in SQLite.
- Promotion rule: a gain of at least 5 points, with a 95% paired bootstrap CI that excludes zero, and a valid-SQL guard (no more than a 2-point drop).
- Seeded rerun tolerance: 1 point.
- All of this was added to docs/prereg.md before any measured run.
**Strongest argument against:** The synthetic dataset may be easier than Spider, so the gain may look larger than it would on a standard benchmark.
**Why it loses:** Spider is likely in Qwen's pretraining data, which would make any gain untrustworthy. It is also share-alike. A synthetic set gives a clean held-out split, and the page says the data is synthetic.
**Reopen if:** the base model's zero-shot execution accuracy on the filtered test set is above 90%, which would leave no room for a 5-point gain.

## D-3: CPU-only torch from the PyTorch index on Linux; CI unchanged

**Date:** 2026-12-05 · **Decided by:** builder (N1.1), engineering call

**Context:** N1.1 adds torch, transformers, peft, accelerate, datasets, numpy and pyyaml. On Linux, torch from PyPI pulls the CUDA wheels (several GB of nvidia packages), which would make every CI run slow for a CPU-only smoke.
**Decision:** `[tool.uv.sources]` takes torch from `https://download.pytorch.org/whl/cpu` on Linux only (`explicit = true`, so nothing else comes from that index); macOS keeps PyPI torch. The lock has no nvidia packages. The CI workflow and its allowlist in tests/test_w01_harness.py are not changed: `uv sync` installs the same way.
**Strongest argument against:** The GPU nodes need CUDA torch, and the lock now pins a CPU build for Linux.
**Why it loses:** Kaggle runs install with pip, which ignores `tool.uv.sources` and keeps Kaggle's own CUDA torch. N2.1 records how it installs.
**Reopen if:** a GPU node has to install through `uv sync`.

## D-4: How execution accuracy and the valid-SQL rate are computed

**Date:** 2026-12-05 · **Decided by:** builder (N1.1), engineering call implementing the owner's metric and guard in D-2; the reading of "parse" is an open question for the owner (below)

**Context:** D-2 and the prereg fix the metric (execution accuracy on the filtered test split) and the guard (the share of outputs that parse as valid SQLite). They do not say how result sets are compared, or what "parse" covers. The filtered eval set holds 3,968 query rows, 495 data-changing rows (INSERT/UPDATE/DELETE) and 26 data-definition rows (CREATE VIEW, CREATE INDEX, ...).
**Decision:**
- Prediction and gold each run on their own fresh, in-memory copy of the row's database (`sql_context`).
- Correct when the rows returned by the last statement match (as a multiset; in order only when the gold SQL has ORDER BY; floats rounded to 6 places; column names ignored) **and** the end state matches: every schema object (type, name, table) and every table's and view's column names and rows. So data-changing and data-definition gold SQL is scored on what it does, not on its empty result.
- Valid SQL: after stripping whitespace and a markdown code fence, every statement compiles (SQLite prepare, via EXPLAIN) against the schema as the earlier statements left it. Unknown tables or columns are invalid, not only syntax errors.
- Model output is untrusted: ATTACH/DETACH denied (authorizer and an attached-database limit of 0), 20M SQLite VM steps per row, 1 MB per value.
- Check on the real eval set: gold scored against itself gives 100.0 execution accuracy and 100.0 valid SQL on all 4,548 rows; a constant `SELECT 1` scores 3.7.
**Strongest argument against:** "Parse" could mean syntax only, which is looser than compiling against the schema.
**Why it loses:** A query that names a column the table does not have is not valid SQL for that database, and the guard exists to catch an adapter that breaks its SQL. The same rule applies to base and adapter. The owner can still choose syntax only (open question in N1.1's RUN-STATE).
**Reopen if:** the owner reads "parse" as syntax only, or wants the eval set restricted to query rows.

## D-5: CPU smoke pipeline design (N1.1)

**Date:** 2026-12-05 · **Decided by:** builder (N1.1), engineering call

**Decision:**
- The smoke trains a tiny, randomly initialised Qwen2-architecture model (hidden 32, 2 layers) built from a config with a byte tokenizer, so no download. LoRA r=4 on q/k/v/o_proj (Qwen2.5's module names), 2 steps, fp32, CPU, through the HF Trainer (the path the GPU nodes use).
- Smoke rows are recorded with `simulated = true`: a random model's numbers measure nothing.
- Split: the dataset's train split, sorted by id and shuffled with seed 0, gives 500 val rows; the eval set is the whole filtered test split (4,548 rows). Prompt template in configs/task.yaml.
- The registry is SQLite (Tech Spec §3). Triggers abort every UPDATE and DELETE, and `simulated` is NOT NULL with no default. DROP TABLE is not blocked; git history covers it once results/ holds real runs.
- The prepared data stays local (data/, gitignored); its manifest (counts, hash, revision, dropped ids) is committed in results/data/.
**Strongest argument against:** A random byte-level model does not exercise the real tokenizer or chat template.
**Why it loses:** The same code takes `model.kind: hf` at N2.1. The pre-run review (L-9) checks the real tokenizer path before any GPU hours are spent.
**Reopen if:** the real-model path at N2.1 needs a different training loop.

## D-6: What "valid SQLite" means, and data-changing rows stay (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** the owner, chosen in session before any measured run

**Decision:**
1. The promotion guard's "parse as valid SQLite" means SQLite can prepare the query against that row's schema. A made-up table or column counts as invalid. This matches the builder's reading in D-4.
2. The held-out set keeps its 495 data-changing and 26 schema-changing rows, scored by the database's end state (D-4). The page reports scores split by query type.
**Why:** hallucinated schema is the typical failure of a weak SQL model, and syntax-only validity would hide it. Keeping every row type matches the training mix, and keeps the prereg's held-out set as written.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why LoRA vs QLoRA vs full fine-tuning, with the measured memory and quality
- [ ] what FSDP / ZeRO shard, and why 2 GPUs fall short of 2x
- [ ] how multi-LoRA serving shares one base model, and what it costs
- [ ] why the promotion rule is set where it is
- [ ] what changes at 8 GPUs and at 70B parameters.

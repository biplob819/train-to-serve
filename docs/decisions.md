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
**Amended 2026-12-09 for N3.1 (owner, D-15):** the 2-GPU scaling run trains Qwen2.5-1.5B-Instruct, not 0.5B. The owner's answer: "Qwen2.5-1.5B (Recommended)", to the question "Which model should the 1-vs-2-GPU scaling run train? Decision D-2 says scaling runs use Qwen2.5-0.5B. But N2.1 trained and promoted Qwen2.5-1.5B-Instruct, the model that gets served, and its measured run (660 tokens/s on 1 T4) is a direct cross-check." The 0.5B model stays the model for the full fine-tune.

## D-3: CPU-only torch from the PyTorch index on Linux; CI unchanged

**Date:** 2026-12-05 · **Decided by:** builder (N1.1), engineering call

**Context:** N1.1 adds torch, transformers, peft, accelerate, datasets, numpy and pyyaml. On Linux, torch from PyPI pulls the CUDA wheels (several GB of nvidia packages), which would make every CI run slow for a CPU-only smoke.
**Decision:** `[tool.uv.sources]` takes torch from `https://download.pytorch.org/whl/cpu` on Linux only (`explicit = true`, so nothing else comes from that index); macOS keeps PyPI torch. The lock has no nvidia packages. The CI workflow and its allowlist in tests/test_w01_harness.py are not changed: `uv sync` installs the same way.
**Strongest argument against:** The GPU nodes need CUDA torch, and the lock now pins a CPU build for Linux.
**Why it loses:** Kaggle runs install with pip, which ignores `tool.uv.sources` and keeps Kaggle's own CUDA torch. N2.1 records how it installs.
**Reopen if:** a GPU node has to install through `uv sync`.

**Amended 2026-12-05 (N1.1 verifier):** with torch in the package metadata, a Kaggle `uv pip install -e .` would have resolved the CPU build from the index, and a plain `pip install -e .` could have swapped Kaggle's CUDA torch for PyPI's current CUDA build. Now torch, transformers, peft, accelerate and datasets sit in the `train` dependency group (`[tool.uv] default-groups = ["dev", "train"]`). `uv sync` installs it locally and in CI. Groups are not package metadata, so pip never installs them. Floors are lowered to what the code needs (torch 2.4, transformers 4.56, peft 0.13). The CPU index stays local to uv on Linux. Kaggle installs with `pip install --no-deps -e .` and keeps its own torch (docs/kaggle.md). tests/test_n11_packaging.py checks all of this; the CI steps are still unchanged.

## D-4: How execution accuracy and the valid-SQL rate are computed

**Date:** 2026-12-05 (amended the same day after the N1.1 verifier) · **Decided by:** builder (N1.1), engineering call implementing the owner's metric and guard (D-2, D-6, D-7)

**Context:** D-2 and the prereg fix the metric (execution accuracy on the filtered test split) and the guard (the share of outputs that parse as valid SQLite; D-6 says what that means). They do not say how results are compared. The held-out set (D-7, D-8) holds 3,152 analytics rows, 39 retrieval rows, 362 data-changing rows and 26 schema-changing rows (results/data/held_out_by_type.json).
**Decision:**
- Prediction and gold each run on their own fresh, in-memory copy of the row's database (`sql_context`).
- Correct when the rows returned by the last statement match **and** the end state matches.
  - Rows are compared as a multiset; in order only when the gold SQL has ORDER BY in its code (not in a string, quoted name or comment). Floats are rounded to 6 places and column names are ignored. Values compare as Python values, so 4 equals 4.0 and TRUE equals 1, but '4' does not equal 4.
  - End state means every schema object (type, name, table). For tables: each column's name, affinity, NOT NULL, default and primary-key position, their indexes (unique, partial, key columns), and their rows. For views: columns and rows. For explicit indexes and triggers: their SQL, normalised for case, spacing and IF NOT EXISTS. So data-changing and schema-changing gold SQL is scored on what it does.
- Valid SQL (D-6): after stripping whitespace and a code fence, every statement compiles (SQLite prepare, via EXPLAIN) against the schema as the earlier statements left it.
- Model output is untrusted (sqlrun.py). The authorizer allows only plain reads, writes and schema changes on the row's own database: no pragmas, no ATTACH/DETACH, no temp objects, no virtual tables, no load_extension or file functions. Limits: 2 s wall clock per database (progress handler plus interrupt timer), 20M VM steps, 100 KB per value, 1,000-byte LIKE/GLOB patterns (so one VM step stays cheap), 2,500 pages, temp storage in memory, a 128 MB process-wide SQLite heap limit, and 50,000 rows or 16 MB fetched per statement.
- Checks on the real held-out set (3,579 rows after D-8, results/data/gretel_manifest.json):
  - gold scored against itself: 100.0 execution accuracy and 100.0 valid SQL;
  - trivial predictions: `SELECT 1 WHERE 0` scores 0.0. `SELECT 1` scores 4.67: 167 rows (4.67%) have the single value 1 as their real gold answer (for example a COUNT of 1). That is a correct answer, not a degenerate match, so those rows stay.
  - Before D-8, `SELECT 1 WHERE 0` scored 3.58, all from the 133 no-op changes D-8 removed.
**Strongest argument against:** Comparing schema details (affinity, index keys, trigger text) is stricter than many text-to-SQL harnesses.
**Why it loses:** Without it, a CREATE INDEX on the wrong column, or a table with the wrong types, scored as correct (verifier finding). The same rule applies to base and adapter.
**Reopen if:** the owner wants schema-changing rows scored differently.

**Amended 2026-12-07 (N2.1 pre-run review 2; scorer `t2s-eval-3`):**
- **`pred_error` per row.** Every scored row of every pass records how its two checks ended, `{"exec": ..., "valid": ...}`, each one of `none`, `error`, `timeout` or `limit`. `none`: the execution ran to its end (right or wrong), or every statement compiled. `error`: SQLite refused it (syntax, a missing table or column, a denied action, a constraint) or there is no SQL. `timeout`: the 2 s wall clock stopped it. `limit`: a sandbox cap stopped it (the VM step budget, pages, the heap, value length, LIKE pattern length, rows or bytes fetched). The flags follow: a correct row has `exec` `none`; `valid` is 1 exactly when `valid` is `none`. A prediction stopped by `timeout` or `limit` is scored wrong, never excluded. Each pass's scores.json counts both checks by kind (`pred_errors`), and check_results recomputes and cross-checks them. Excluded rows (gold failures) carry no `pred_error`; their reason is now `timeout`, `limit` or `error` on the same rule.
- **Validity has its own fresh budget per statement.** The validity check runs on its own database, apart from the execution check. Each statement's compile (EXPLAIN), and each run of an earlier statement to apply its schema changes, gets its own fresh 2 s and VM step budget, so no statement inherits wall-clock time the context or an earlier statement used. Before, they shared one 2 s deadline: an earlier statement run after a slow one had used it up was stopped at once, its schema change was lost, and a later statement then failed to compile, so validity depended on CPU speed. (An EXPLAIN itself is never stopped by the step budget or a passed deadline on this SQLite; checked in review 2.) An earlier statement that fails or is stopped while it runs leaves the schema as it was before it, as before. The only way CPU speed can still change validity is one earlier statement that on its own runs past 2 s, which the execution check stops too (and records as `timeout`).
- **Reading the end state.** A budget hit (the deadline, VM steps, rows or bytes fetched) while reading the end state classifies the run as `timeout` or `limit`, the same as a stop during the SQL itself (a gold row is then excluded with that reason); only an object that errors when read, such as a view over a dropped table, is `unreadable` and compared as such (re-review of d5ee7ef).
- **End-state floats.** Floats in the end state (table and view rows) are rounded to 6 places in both, the same rule as the rows a query returns, so `0.1 + 0.2` and `0.3` written into a table compare equal, as they already did when selected. Re-running real prep with this end state gives the same data hash (b2015433…) and the same drop counts (the D-8 no-op filter uses the same comparison).

## D-5: CPU smoke pipeline design (N1.1)

**Date:** 2026-12-05 · **Decided by:** builder (N1.1), engineering call

**Decision:**
- The smoke trains a tiny, randomly initialised Qwen2-architecture model (hidden 32, 2 layers) built from a config with a byte tokenizer, so no download. LoRA r=4 on q/k/v/o_proj (Qwen2.5's module names), 2 steps, fp32, CPU, through the HF Trainer (the path the GPU nodes use).
- Smoke rows are recorded with `simulated = true`: a random model's numbers measure nothing.
- Split: the dataset's train split, sorted by id and shuffled with seed 0, gives 500 val rows; the eval set is the whole filtered test split (3,579 rows after D-8). The dataset revision is pinned in configs/task.yaml. Prompt template in configs/task.yaml.
- The registry is SQLite (Tech Spec §3). Triggers abort every UPDATE and DELETE, and `simulated` is NOT NULL with no default. DROP TABLE is not blocked; git history covers it once results/ holds real runs.
- The prepared data stays local (data/, gitignored); its manifest (counts, hash, revision, dropped ids) is committed in results/data/.
**Strongest argument against:** A random byte-level model does not exercise the real tokenizer or chat template.
**Why it loses:** The same code takes `model.kind: hf` at N2.1. The pre-run review (L-9) checks the real tokenizer path before any GPU hours are spent.
**Reopen if:** the real-model path at N2.1 needs a different training loop.

**Amended 2026-12-05 (N1.1 verifier):**
- `INSERT OR REPLACE` / `REPLACE` rewrote a recorded row, because the implicit delete fires no delete trigger. Every table now also has a BEFORE INSERT trigger that aborts when the key already exists. That stops REPLACE, UPSERT and duplicate inserts.
- `simulated` is enforced by the database too (NOT NULL with no default, and CHECK in (0, 1)), and a test inserts raw rows to prove it.
- The quality table now has ibench's QUALITY columns (schema version 1, tag v0.2.0): one row per metric, with model, precision, eval_set, metric, score, ci_low, ci_high and evalkit_version, plus adapter_id, data hash, n, git sha and `simulated`. evalkit_version is `t2s-evalstub-1` until the EvalKit wrapper replaces the stub. ibench itself is pinned at N5.1 (CLAUDE.md), where the export is checked against ibench's pandera schema; until then a test pins the column names.
- The registry records its schema version in `PRAGMA user_version` (now 2). Opening a file with another version raises an error; rows are never migrated in place.

## D-6: What "valid SQLite" means, and data-changing rows stay (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** the owner, chosen in session before any measured run

**Decision:**
1. The promotion guard's "parse as valid SQLite" means SQLite can prepare the query against that row's schema. A made-up table or column counts as invalid. This matches the builder's reading in D-4.
2. The held-out set keeps its 362 data-changing and 26 schema-changing rows, scored by the database's end state (D-4). The page reports scores split by query type. (Count corrected 2026-12-07: this entry said 495, the count before D-8 dropped 133 no-op changes; results/data/held_out_by_type.json.)
**Why:** hallucinated schema is the typical failure of a weak SQL model, and syntax-only validity would hide it. Keeping every row type matches the training mix, and keeps the prereg's held-out set as written.

## D-7: Held-out set drops queries with an empty or all-NULL gold result (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** the owner, in session, before any measured run

**Context:** The N1.1 verifier showed that a query row whose gold result is empty (or all NULL) is matched by any prediction that returns nothing, so those rows reward empty output.
**Decision:** The held-out set drops query rows (the gold's last statement returns a result set) whose gold result is empty or all NULL. Data-changing and schema-changing rows stay, scored by end state (D-6). The prereg held-out line says so. The trivial-baseline scores (`SELECT 1 WHERE 0`, `SELECT 1`) are reported next to the kept count, in D-4 and the manifest.
**Effect at revision 740ab236:** 3,712 of 5,851 test rows kept. Dropped: 193 whose context fails, 1,110 whose gold SQL fails, and 836 with an empty or all-NULL gold result.

## D-8: Held-out set also drops changes that leave the database unchanged (owner, 2026-12-06)

**Date:** 2026-12-06 · **Decided by:** the owner, in session, before any measured run

**Context:** After D-7, 133 kept data-changing rows had gold SQL that leaves the test database exactly as it was (for example a DELETE or UPDATE that matches no row). Any no-op output matches them, so they cannot tell models apart. They gave `SELECT 1 WHERE 0` 3.58 points.
**Decision:** The held-out set also drops non-query rows whose gold SQL leaves the database (data and schema, as compared in D-4) unchanged. Real data- and schema-changing rows stay, scored by end state (D-6). The prereg held-out line says so.
**Effect at revision 740ab236:** 3,579 of 5,851 test rows kept. Dropped: 193 whose context fails, 1,110 whose gold SQL fails, 836 with an empty or all-NULL gold result (D-7), and 133 no-op changes. Trivial baselines: `SELECT 1 WHERE 0` 0.0, `SELECT 1` 4.67 (real answers of 1; D-4).

## D-9: N2.1 run design: the T4 training settings, vLLM for the held-out eval, explicit decoding, and the guards

**Date:** 2026-12-06 · **Decided by:** builder (N2.1), engineering call implementing the owner's D-2, D-6, D-7, D-8 and the prereg

**Context:** N2.1 is the first measured run: the 1-GPU throughput baseline N3.1 divides by, and the first test of the promotion rule and the 1-point repeatability check. The T4 has no bf16 and no FlashAttention-2. Qwen2.5-Instruct's generation_config.json turns on sampling and repetition_penalty 1.1. Kaggle time is scarce and runs take turns across the workspace.
**Decision:**
- **Model:** Qwen2.5-1.5B-Instruct, as D-2 says (the N2.1 brief said "base"; D-2 binds), at Hub revision 989aa798 (pinned in configs/train/lora_1gpu.yaml).
- **Training:** frozen float16 base, LoRA weights cast to float32, fp16 mixed precision with loss scaling, `attn_implementation: sdpa`, non-reentrant gradient checkpointing, LoRA r=16 / alpha 32 / dropout 0.05 on all seven projections, 1,000 steps at 8 x 2 (16,000 examples), lr 2e-4 cosine with 30 warmup steps, seq_len 512, seed 0 set before the LoRA init. Guards: a memory probe on the longest micro-batch before step 1 (it stops on a non-finite loss too, so an fp16 overflow shows before step 1), a stop on a non-finite loss, and a time guard: at step 25 the run is projected as the time so far plus the remaining steps at the rate measured from step 5 to step 25 (warm-up left out), again at step 200, and it stops if the projection exceeds 120 minutes of training (90 before the re-review of d5ee7ef). Padding makes the compute tokens 1.68x the real ones (reproduced in review 2 from the Trainer's own dataloader order: results/data/train_padding_laptop.json), and model load, tokenising 99.5k rows, the probe and the saves come on top of the training loop, so each training step's notebook budget is 160 minutes, 40 over the guard. Reproduced from the committed padded-token count (re-review of d5ee7ef): a 90-minute guard trips below about 750 padded tokens/s, only 6% under the slow-end estimate of 800 tokens/s, which a slower T4 would cross and lose run-a with the session's quality results; the 120-minute guard trips only below about 562 padded tokens/s, and at 800 the training loop takes about 5,060 s, 70% of it.
- **Throughput:** `tokens_per_s` now counts every non-pad input token (the usual training throughput); N1.1 counted label tokens only. Label tokens/s, samples/s, and a steady-state rate after the probe steps are recorded too.
- **Eval engine: vLLM** on the T4 for all four passes (base, base-chat, run-a, run-b), in its own venv (inference-bench's install pattern), one engine with `enable_lora`. HF generate on a T4 is about 1-1.5 h per pass for 3,579 rows (about 5 h for four); vLLM is about 10-20 minutes. Set explicitly (L-9): `dtype=float16`, `enable_prefix_caching=False`, `generation_config="vllm"`, temperature 0, top_p 1, repetition_penalty 1.0, stop `###` plus stop ids <|im_end|> and <|endoftext|>, seed 0, prompts as token ids (the same tokenisation as training). HF generate stays as the CPU-tested path (the model's generation config replaced by an explicit greedy one), not a Kaggle fallback: four HF passes take about 5 h against a 75-minute eval budget, so a failed vLLM install fails setup (pre-run review). `use_tqdm=False` on every generate call. Each pass's generations.jsonl and meta.json are written as soon as that pass finishes (review 2). vLLM is pinned on both driver paths: `vllm==0.34.0` from PyPI on CUDA 13 (PyPI's latest on 2026-12-07), the CUDA 12.9 build of 0.32.0 otherwise. Before any training, `t2s vllm-smoke` (25-minute budget, the model download included) starts the engine exactly as the eval does, runs 4 base prompts, then the same batch through an all-zero adapter (float16 LoRA kernels on sm75; every output must stay identical) and through a small seeded random adapter of the run's shapes and rank 16 (at least 1 of 4 outputs must change, or the LoRA path does nothing), and fails on empty, degenerate or SQL-less output (any SQL statement keyword counts: one of the four prompts is a DELETE). Its report is published as results/n21/smoke.json, pass or fail.
- **Prompt:** the fixed raw template in configs/task.yaml for base and adapters (the prereg comparison). `base-chat` (the same text in Qwen's chat template) is reported alongside as a secondary base number, labelled post hoc in summary.json, and is not used by the promotion rule (the owner's D-11 fixes the comparison as base raw vs run-a). The same SQL extraction for every pass: cut at `###`, take a fenced block's content, strip.
- **Seeded rerun:** run-b, same config and seed, in the same session on the same GPU, after run-a (not in parallel on the second T4, which would contaminate the throughput baseline).
- **Held-out set on Kaggle:** prep pins the eval rows to the committed manifest's ids (`--eval-ids-from`) and fails unless the data hash matches, so Kaggle's SQLite build cannot change the set. Gold rows that fail or time out at eval time are recorded exclusions, shared by every pass (closes an N1.1 open item).
- **End state** also compares foreign keys and CHECK constraints (closes an N1.1 open item). No held-out gold declares either, but 15 training rows do, so a tuned model can emit them. Scorer version `t2s-eval-2` (now `t2s-eval-3`, D-4 amendment of 2026-12-07). Re-running real prep with the new end state gives the same data hash (b2015433…) and the same drop counts.
- **Notebook failure handling** (pre-run review; review 2): every step runs as its own process group and is killed with all its children (vLLM's EngineCore included) at its budget. Every step, setup and the smoke included, goes through the same wrapper: a failure skips the later steps, `session.json` records `failed_step` and the error tail, and the results zip is still written (by the notebook itself if t2s never installed). The last cell prints a loud FAILED banner instead of raising: Kaggle's documentation does not say a version that errors keeps its output files, and session.json already records the failure. session.json and summary.json record the sha256 of docs/prereg.md; the depth-1 clone has no history, so `t2s land` reads the prereg's last commit from the full repo at the tag. A config with `device: cuda` refuses to run without CUDA instead of falling back to the CPU.
- **Measured-run guard:** a `simulated: false` config refuses to train, generate or score unless prereg has no unfilled slot and the data hash and eval count equal the committed manifest. `t2s bundle` refuses weight files.
- **GPU samples:** a small nvidia-smi poller in t2s writes ibench's GPU_SAMPLES columns, because ibench is pinned at N5.1 (D-5). N5.1 replaces it with `ibench.gpu` and validates every export against ibench's schemas.
**Strongest argument against:** the held-out numbers come from vLLM (with its LoRA kernels), not from the HF model that was trained, and fp16 kernels can break rare greedy ties differently.
**Why it loses:** every pass, base included, goes through the same engine, so the comparison is like for like; N5.1 serves these adapters with vLLM, so the eval matches how they are served.
**Reopen if:** vLLM does not run on the T4 (the smoke or setup fails; then the eval engine is decided again before another session). (Amended 2026-12-07: a second clause let the comparison be chosen after the results; it is removed, and D-11 fixes the comparison.)

## D-10: `t2s land`: how the owner's Kaggle zip comes into the repo (N2.1)

**Date:** 2026-12-07 · **Decided by:** builder (N2.1), engineering call; the manager asked for the tool, the layout and the checks below are the builder's

**Context:** The owner downloads `n21_results.zip` from Kaggle and hands it back. The zip is outside input and could carry weights, paths that escape a folder, or numbers that do not follow from their own per-row flags. Results are published pass or fail (prereg).
**Decision:**
- `uv run python -m t2s land <zip> [--smoke smoke.json]` (or `make land ZIP=... [SMOKE=...]`). The zip is inspected before anything is written: no absolute, `..`, `.`, empty or backslash path parts, no symlinks or special files, no encrypted entries, no duplicate names (ignoring case), size caps (256 MiB zip, 512 MiB in all, 128 MiB a file, 400 entries), one top-level folder `n21/` (what `t2s bundle` writes), only the files a run produces, no weights (every suffix in `guards.WEIGHT_SUFFIXES`). It is extracted by hand into a fresh temp folder, never `extractall`, nothing executable, and read only as JSON, text and a read-only SQLite file; nothing in it is imported or run. Every structural problem is printed, not the first.
- It then checks the contract: `baseline.check_results`, every field `tests/test_n21_baseline_run.py` reads, and provenance from the repo at the tag: session commit and summary and registry git sha equal the tag's commit, the prereg at the tag equals the prereg in the working tree, model revision, data hash, config hash, 3,579 rows, T4 and driver, adapter hashes (the same in train summary, registry and eval meta), `failed_step` None, the 1 Hz GPU samples. The notebook writes no `run.json` and no prereg hash; the tag's commit pins the prereg, so the tool compares the prereg at the tag with the one now.
- The vLLM smoke report is written by the notebook to `/kaggle/working/n21/smoke/`, outside the results zip. The tool re-checks it from its outputs when it is passed with `--smoke` or found as `smoke.json` in the zip, and lands it as `results/n21/smoke.json`. Without it, the run lands with a loud warning (the notebook stops before training if its smoke fails, so a completed run implies a pass); `--require-smoke` makes it a refusal.
- On PASS the files are copied to `results/n21` through a staging folder and an atomic rename, never over an existing folder with content. A run with `failed_step` set lands labelled `partial` (a `LANDING.json` with the status, the zip's sha256 and the provenance), because results are published pass or fail; a full-claim zip with problems is refused.
- The tool drafts the `docs/compute-log.md` row ($0) and prints the next commands in order: the contract test (the `tests` command exactly as `harness/gates.tsv` writes it), `python3 harness/node_converge.py N2.1`, then `git add` and `git commit`. It makes no commit, leaves catalog status to the verifier and sends nothing upstream.
**Strongest argument against:** A strict allow-list may refuse a harmless extra file the notebook starts writing later.
**Why it loses:** the refusal names the file, and widening the list is a one-line change with a test; a lenient list would let anything ride in on a public repo.
**Reopen if:** the notebook's output layout changes (then the layout list and `test_every_session_field_the_landing_check_reads_is_written_by_the_notebook` change in the same commit).

**Amended 2026-12-07 (N2.1 pre-run review 2; the notebook now runs tag `t2s-n21-v2`):**
- The smoke report is inside the zip (`n21/smoke.json`, written by `t2s vllm-smoke --publish`), check_results requires it and re-checks it from its outputs, and the tool checks it again. The separate `--smoke` file and `--require-smoke` are dropped, not kept as a fallback: a second, unhashed input with its own path checks added risk and nothing the zip does not now carry. `make land` takes only `ZIP=`.
- A partial run may have failed at any step but `package`, setup and the smoke included. One that failed at setup is checked for provenance only (provider, tag, commit, prereg sha256, error); GPU, driver and package versions may be missing. One that failed at the smoke lands with the smoke's problems as notes (that report is the evidence); one that failed later must carry a passing smoke report.
- session.json and summary.json must carry the sha256 of docs/prereg.md at the tag. LANDING.json adds the prereg's last commit, read with `git rev-list -n 1 <tag> -- docs/prereg.md` from the full history.

**Amended 2026-12-09 (N2.1 pre-run review 3 and Kaggle attempt 1; the notebook now runs tag `t2s-n21-v3`):**
- `package` is a failable step too: when `t2s bundle` fails after every other step passed, the notebook rewrites session.json with `failed_step: package` and zips the session record (session.json, the freezes, smoke.json) itself, and the tool lands it as partial with a passing smoke report required. Before, such a zip said `failed_step: null` and could only be refused as an incomplete full run.
- A partial zip holds nothing a step after its failed step writes (`land.written_by`: smoke.json by the smoke, the registry and runs/run-a by train-run-a, runs/run-b by train-run-b, generations, meta and the eval GPU samples by generate, the rest by score; session.json and the freezes by the session cell). Such a file means two sessions or steps were mixed in one folder, and is refused by name.
- The expectations come from the tag only: the train config merged over its task config, and the held-out manifest, are read with `git show <tag>:...`, as the notebook cloned them. The working tree may move on after the tag; only its prereg is read, to compare with the tag's.

## D-11: The promotion rule compares base (raw template) with run-a, fixed before the run (owner, 2026-12-07)

**Date:** 2026-12-07 · **Decided by:** the owner, in session, before any measured run. The owner picked "Base raw vs run-a, fixed now (Recommended)" from the options the second pre-run review raised.

**Context:** D-9's "Reopen if" let the owner decide what the promotion rule compares if the base model scored near zero under the raw template while base-chat did not, which is a choice made after seeing the results.
**Decision:** The promotion decision compares the base model with the raw template against run-a (the LoRA adapter), whatever the scores are. The base model with its chat template is reported alongside as a secondary number, clearly labelled post hoc, and can't change the decision. The clause in D-9 that let the owner choose the comparison after the results is removed.
**Where it shows:** promotion.json `comparison`; summary.json `secondary.base-chat` (`post_hoc: true`, with its note); check_results fails a results folder where either is missing or does not follow from the scores.

## D-12: Kaggle attempt 1 is a logged attempt, not a landed partial result (N2.1)

**Date:** 2026-12-09 · **Decided by:** builder (N2.1), engineering call under D-10's rules

**Context:** Attempt 1 (kernel version 1, tag `t2s-n21-v2`) failed at train-run-a after 0.26 min, before the first training step, on an environment error (Kaggle's torchao 0.10.0 under peft 0.21.2). Its zip (sha256 1c5c0381c7c5deba9eeb68dd9c14fa493e7b891c85ea0cd0b19f5755ac2f911d) holds session.json, a passing smoke report, the registry with one started run, and the two freezes. D-10 lands a failed run in results/n21 labelled partial, and the contract test fails on a committed partial run by design.
**Decision:** The zip is not landed. The attempt is published as a logged attempt: a docs/compute-log.md row, the RUN-STATE history entry with the error, the versions, the step times, the smoke outcome and the zip's sha256. The measured result comes from the rerun at `t2s-n21-v3`, which lands in an empty results/n21.
**Why:** It carries no measured number of TS-02 (no training step, no eval, no score), so there is nothing to publish beyond what the log rows say. Landing it in results/n21 would fail the contract test, and so every converge of N2.1, until the rerun replaced it, and D-10 never lands over an existing run, so the rerun would first have to move it aside. The results-are-published rule is met by the logged record.
**Strongest argument against:** Results are published pass or fail, and the zip's own smoke report is the first evidence that vLLM 0.34.0 runs LoRA on a T4.
**Why it loses:** the smoke outcome is quoted in RUN-STATE with the zip's hash, and the rerun publishes its own smoke report with the measured run, under the same checks.
**Reopen if:** a failed attempt produces any measured TS-02 number (a training step, an eval pass or a score): then it lands partial under D-10.

## D-13: The gold-exclusion limit is 1% of the held-out rows (owner, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** the owner, in session, choosing "Keep 1% (Recommended)" from the options a pre-run review raised (the limit had been a builder's guard, not in the prereg).

**Decision:** a measured N2.1 run whose gold SQL times out or errors on 1% or more of the 3,579 held-out rows (36 rows or more) cannot make TS-02 green; the contract test (tests/test_n21_baseline_run.py) enforces it. The excluded count is published with the run either way.
**Also confirmed the same day:** D-12 (attempt 1 logged, not landed), the owner choosing "Keep it as is (Recommended)".

## D-14: N3.1 run design: one process per GPU, consumed tokens, same work step for step, and the checks (N3.1)

**Date:** 2026-12-09 · **Decided by:** builder (N3.1), engineering call. The strategy, the model, the batch, the steps, the baseline, the repeats, what the 70% applies to, the quality check, the target loss and the timing are the owner's (spec.md, OD-1 to OD-10) and are not decided here.

**Context:** TS-03 asks for the scaling efficiency of a 2-GPU LoRA run against ideal 2x, with memory per GPU, on Kaggle's 2x T4 (PCIe, no NVLink). A throughput ratio means something only if both runs did the same training; the HF Trainer's own counts and wrappers make that easy to get wrong without an error (L-9, L-15, L-17).
**Decision:**
- **Launch:** `t2s launch --nproc N -- <t2s command>` runs `torch.distributed.run --standalone --max-restarts 0 --local-addr 127.0.0.1`. No restarts: a guard that raises on one rank ends the run on both. Rank r binds `cuda:r` before the model moves; rank 0 alone opens the registry and writes the results; every rank's records and GPU samples are gathered to it.
- **Refusals before the model loads:** a world size other than the config's `gpus`; two or more visible GPUs in a 1-process CUDA run (the Trainer would wrap DataParallel); fewer visible GPUs than processes; `max_steps x global batch` past one epoch (accelerate pads the last shard, and the runs would see other examples). **After the Trainer wraps the model:** the wrapper must be the config's strategy (on this CPU the Trainer ran DDP for an FSDP config without a word).
- **DDP settings set explicitly** (L-9): backend, `find_unused_parameters: false` (the Trainer turns it on for a PeftModel), a 600 s process-group timeout. FSDP is FSDP2 with activation checkpointing in `fsdp_config` and the Trainer's gradient checkpointing off; only the GPU can run it (OD-1).
- **Tokens are counted where they are consumed:** a `training_step` override sums non-pad (attention mask) and padded (`input_ids.numel()`) tokens per rank and per optimizer step. The collator's count, N2.1's `train_tokens`, includes one prefetched micro-batch per rank, so it differs between world sizes; it is kept for comparison only.
- **Comparable or no verdict:** `t2s scaling-report` gives E = R_2 / (2 x R_1) (steady window: steps 26 to S on rank 0's clock) only when the configs differ in `gpus`, `dist_backend`, `dist`, `prereg_amendment` and `train.grad_accum` alone with the same global batch, both summaries are their configs' runs (config hash, world size, wrapper), the steps and probe window agree, every per-step token count is identical in both runs, and the step, rank and summary totals add up. Otherwise `comparable: false` with the reasons. The report is recomputed from the run files by the landing and by the contract test; the N2.1 cross-check is reported, never judged.
- **dist-check before training** (L-17): the run's strategy through `t2s.train.train` on a tiny local model for 2 steps, the ranks' LoRA weights bit-identical afterwards, then a timed all-reduce (3 warm-up, 10 timed) of a float32 tensor of the run's LoRA size; NCCL's version, P2P access, `NCCL_*` variables and topology recorded. No NCCL variable is set by the notebook. The dist-check sets its own 120 s process-group timeout (`distcheck.CHECK_TIMEOUT_S`), so a hung collective ends with NCCL's message inside the 10-minute dist-check budget; the training runs keep 600 s.
- **Prereg amendment:** a measured N3.1 command refuses until docs/prereg.md holds "## Amendment 1: N3.1 2-GPU scaling" with every slot filled (`OWNER TO SET` is an unfilled slot everywhere) and the Strategy, Model, Global batch and Steps slots agreeing with every config of the run. The 1-GPU baseline in the N3.1 session takes `--prereg n31`; N2.1's own runs are unaffected.
- **Landing:** `t2s land ZIP --node N3.1` uses D-10's zip rules with N3.1's layout, reads the configs, the prereg and the manifest from the tag, lands a failed step as partial (nothing a later step writes, nor the failed training step's run files), and recomputes scaling.json.
**Strongest argument against:** requiring identical per-step tokens makes the report refuse a run that differs only by a harmless data-order change, and then there is no number.
**Why it loses:** with the same seed, sampler and global batch the 2 ranks' shards together are the 1-GPU run's accumulated micro-batches (shown on the CPU, bit-identical losses); if that ever fails on the GPU, a ratio of throughputs would compare different work, and publishing "not comparable" with the reason is the honest result.
**Reopen if:** the owner's OD-1 picks FSDP or ZeRO (then the wrapper, the memory facts and the notebook's strategy step change), or the GPU run shows the per-step tokens differ.

## D-15: N3.1 runs DDP on Qwen2.5-1.5B with the recommended settings (owner, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** the owner, in session at about 15:45Z, before any measured N3.1 run, answering N3.1's open decisions (spec.md, OD-1 to OD-10) in the question widget. The questions and answers, word for word:

- Q: "Which multi-GPU method should it use? The PRD names "FSDP or DeepSpeed ZeRO". But the 1.5B model with LoRA already fits on one T4, so FSDP would mostly measure the overhead of splitting up a model that doesn't need it. Plain DDP (data parallel) measures the best that 2x T4 can do." A: "DDP only (Recommended)". The option said: one 2-GPU DDP run, with the PRD, graph row and Tech Spec wording amended to match and the owner's answer quoted as the reason.
- Q: "Which model should the 1-vs-2-GPU scaling run train? Decision D-2 says scaling runs use Qwen2.5-0.5B. But N2.1 trained and promoted Qwen2.5-1.5B-Instruct, the model that gets served, and its measured run (660 tokens/s on 1 T4) is a direct cross-check." A: "Qwen2.5-1.5B (Recommended)". The option said D-2 is amended for N3.1, with the answer quoted.
- Q: "The other choices, as recommended: global batch 16 (the same micro-batches as N2.1); 1,000 steps; the 1-GPU baseline re-measured in the same Kaggle session; one run of each; the 2-GPU adapter not evaluated here; the 70% applies to steady-state efficiency, steps 26-1,000; time to N2.1's final loss + 5% reported but not judged; run before Dec 12: one free session, about 1.9 h expected, 6.25 h cap. Accept these?" A: "Accept all (Recommended)".

**Decision:** OD-1 (a) DDP only; OD-2 (a) Qwen2.5-1.5B-Instruct; OD-3 (a) global batch 16; OD-4 (a) 1,000 steps; OD-5 (a) the 1-GPU baseline re-measured in the same session, N2.1 run-a as a cross-session check; OD-6 (a) one run of each; OD-7 (a) the 2-GPU adapter not evaluated in N3.1; OD-8 (a) the 70% applies to the steady-state efficiency of the DDP run, steps 26 to 1,000; OD-9 (a) the time to a trailing 50-step mean loss at or below 0.2125, reported, not judged; OD-10 (a) one free Kaggle session before 2026-12-12 (about 1.9 h expected, 6.25 h cap).
**Where it shows:** docs/prereg.md, "Amendment 1: N3.1 2-GPU scaling" (every slot filled from these answers; the draft file is removed); the PRD, the Tech Spec, docs/graph/graph.md and the TS-03 row of docs/graph/catalog.tsv now say DDP, quoting the first answer; D-2 carries an amendment line for N3.1. The FSDP config (configs/train/lora_2gpu_fsdp.yaml) stays in the repo, built and tested on the CPU, and the amendment's Strategy slot refuses a measured run of it.
**Reopen if:** the dist-check or the DDP run cannot run on Kaggle's 2x T4 (then the strategy, and so this amendment, goes back to the owner before any other run).

## D-16: Standing go to push main and tags after a READY review or a verifier pass (owner, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** the owner, in session at about 15:35Z, choosing the option "Yes, standing go (Recommended)" in the question widget (recorded by the builder).

**Context:** This repo's pushes to origin, from `git reflog show refs/remotes/origin/main` (UTC; the local clock is +0530):
- 2026-12-05: 85ca375 (14:25:37Z), b69c13c (17:17:24Z), 2fa0289 (19:03:56Z), d229a7a (21:22:19Z; tag `t2s-n21-v1` points at it).
- After 2026-12-05: 6940f43 (2026-12-07 13:53:59Z; tag `t2s-n21-v2`), 0e2c848 (2026-12-09 07:36:33Z; tag `t2s-n21-v3`) and db2f082 (2026-12-09 13:18:39Z).
The pushes after 2026-12-05 were made with no explicit go from the owner. The owner's push approvals were all given on 2026-12-05. 2fa0289 and d229a7a were pushed on 2026-12-06 by the local clock, so whether the 2026-12-05 approvals covered them is the owner's reading, not settled here. The local reflog does not record when each tag was pushed; the three tags are on origin. No record in this repo says the owner pushed. One line in L-8 said every push gets the owner's diff review, and it is corrected.
**Decision:**
- The question: "From now on, may I push main and tags to the biplob819 repos whenever a fresh review says READY or a verifier passes?"
- The owner's answer: "Yes, standing go (Recommended)".
- It covers pushes from then on, after a fresh READY review or a verifier pass, under the account biplob819 only (`gh auth status` first). It does not approve the earlier pushes after the fact; they are recorded above as made without an explicit go.
**Reopen if:** the owner withdraws or narrows the go.

## D-17: N4.1 run design: QLoRA as N2.1's config plus the method keys, a 4-bit check both ways, and the method report (N4.1)

**Date:** 2026-12-10 · **Decided by:** builder (N4.1), engineering call. The methods, the model, the QLoRA recipe, the batch, the steps, the LoRA side, the repeats, the eval engine, the memory, speed and quality criteria, the target loss and the timing are the owner's (specs/N4.1-lora-vs-qlora/spec.md, OD-1 to OD-10) and are not decided here. The CPU build follows the recommended option of each OD so it can be tested; an answer that picks another option needs build work, tests first, before the tag.

**Context:** TS-04 asks for a memory, speed and quality table of LoRA against QLoRA. A QLoRA number means something only if the base really loaded in 4-bit and everything else was the LoRA run's; bitsandbytes and peft fall back or reshape things quietly (L-9, L-15, L-17).
**Decision:**
- **Config:** configs/train/qlora_1gpu.yaml is `base: lora_1gpu.yaml` plus `method: qlora`, a `quant` block with every BitsAndBytesConfig argument set (`load_in_4bit`, `bnb_4bit_quant_type`, `bnb_4bit_use_double_quant`, `bnb_4bit_compute_dtype`) and `prepare_kbit_training`, `prereg_amendment: n41` and a 150-minute training guard. `t2s.methods.METHOD_KEYS` lists these keys; `dist.comparable_problems` refuses any other difference. QLoRA is 1 GPU only. A full fine-tune is not a method here.
- **Load:** a qlora Hub model loads with its BitsAndBytesConfig and `device_map={"": <this GPU>}`; there is no CPU path for a 4-bit base, and a 4-bit model is never moved with `.to()`. With `prepare_kbit_training`, peft's `prepare_model_for_kbit_training` (non-reentrant checkpointing) runs before the same seeded LoRA init as method lora.
- **Quantization check both ways, before the registry and the Trainer:** a measured qlora run must have `is_loaded_in_4bit` and at least one bitsandbytes `Linear4bit` layer; a lora run must have neither. The summary records `method`, `quant`, `quantized`, `linear4bit_modules` and `trainable_params`. `t2s quant-check` runs the real 4-bit path (load, check, k-bit preparation, LoRA, one fp16 forward and backward pass) in setup, on the GPU, before any training (L-17).
- **Comparable or no verdict:** `t2s method-report` scores base, run-lora and run-qlora against one set of gold outcomes and writes methods.json only as "comparable" when the configs differ in METHOD_KEYS alone, both summaries are their configs' runs (N3.1's checks plus the method and the 4-bit facts), the steps, data and per-step tokens are identical, a measured run has its memory figures, and the three passes cover the same rows and exclusions with the same engine, engine settings and sampling, each adapter's sha256 its run's. Otherwise "not comparable" with the reasons. Memory is peak allocated CUDA memory; speed is N3.1's steady tokens/s; quality is execution accuracy with QLoRA minus LoRA and its 95% paired bootstrap CI, and each adapter's promotion decision against base.
- **Criteria:** the report applies only the forms spec.md lists under "Slot forms" (they were in docs/prereg-n41-draft.md, removed once the owner answered, D-18) ("reported, not judged", a memory or speed percentage, a point or CI-lower-bound margin in points, the promotion rule); the guard refuses any other wording, so no criterion is guessed from free text.
- **Guard and landing:** every measured N4.1 command (`train` on the QLoRA config or with `--prereg n41`, `generate --prereg n41`, `quant-check`, `method-report`) refuses until docs/prereg.md holds "## Amendment 2: N4.1 LoRA vs QLoRA" with every slot filled and agreeing with the configs. `t2s land ZIP --node N4.1` uses D-10's zip rules and N3.1's flow with N4.1's layout and recomputes methods.json.
**Strongest argument against:** requiring a `Linear4bit` layer ties the check to bitsandbytes' class name, which a later bitsandbytes could rename, and then a real QLoRA run would refuse.
**Why it loses:** a refusal costs a setup minute (quant-check fails before training, with the counts in its report); a fallback to an fp16 base would publish LoRA's numbers under QLoRA's name.
**Reopen if:** the owner's answers pick an option the CPU build does not cover (OD-1 b or c, OD-2 b to d, OD-4 b or c, OD-5 b to d), or the GPU shows bitsandbytes 0.50.2 cannot run on the T4.

## D-18: N4.1 runs the recommended LoRA-vs-QLoRA design, with a quality pass at -2 points and a full fine-tune memory-fit probe (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** the owner, at about 10:35Z, before any measured N4.1 run, answering N4.1's open decisions (specs/N4.1-lora-vs-qlora/spec.md, OD-1 to OD-10) in the question widget of the orchestrating session; the orchestrator relayed the questions and answers to the builder word for word, and the builder recorded them. The questions and answers, word for word:

1. Q: "train-to-serve N4.1 (LoRA vs 4-bit QLoRA on Qwen2.5-1.5B): accept the builder's recommendations for the setup? These are: the standard NF4 QLoRA recipe with everything else as in N2.1; re-run LoRA in the same session; one run per method; score QLoRA's adapter through the same vLLM engine (the 4-bit vs 16-bit base mismatch stated as a limit); memory and speed reported, not judged; time to the N3.1 target loss reported." A: "Accept all (Recommended)". The option said: "OD-2 a, OD-3 a, OD-4 a, OD-5 a, OD-6 a, OD-7 a, OD-9 a. No extra build work. About 2.5–3.1 h on Kaggle."
2. Q: "What counts as a pass for QLoRA's quality? Paired results from N2.1 suggest the 95% confidence interval is about ±1.3 points. So with N = 1, QLoRA would fail even if it were exactly as good as LoRA." A: "Promotion rule + within 2 pts". The option said: "(c)+(d), N = 2: QLoRA passes your existing promotion rule against the base model, and the lower bound of the 95% CI of QLoRA minus LoRA is at least -2 points."
3. Q: "Full fine-tune: the PRD says to include it only if it fits on the free GPUs. What should N4.1 do about it?" A: "Memory-fit probe only (Recommended)". The option said: "OD-1 b: load Qwen2.5-0.5B for full training and run one forward and backward pass on the longest batch. A measured yes or no in about 10 min, with some build work."
4. Q: "When should N4.1 run?" A: "This week if it fits (Recommended)". The option said: "OD-10 a: before the Dec 12 reset, using spare quota after the sweep, if the build and review are done in time. Otherwise first thing next week."

**Decision:** OD-1 (b) a memory-fit probe of a full fine-tune of Qwen2.5-0.5B-Instruct, reported as fits or does not fit with its peak memory, not judged (the probe is built, tests first, with its own step budget); OD-2 (a) Qwen2.5-1.5B-Instruct at 989aa798, global batch 16, 1,000 steps, NF4, double quantization, fp16 compute dtype and peft's `prepare_model_for_kbit_training`, everything else N2.1's; OD-3 (a) LoRA re-measured in the same session with N2.1's config; OD-4 (a) one run of each method; OD-5 (a) both adapters evaluated through one vLLM engine on the fp16 base, the NF4-trained adapter on an fp16 base stated as a limit; OD-6 (a) memory reported, not judged; OD-7 (a) speed reported, not judged; OD-8 (c) and (d) with N = 2: QLoRA passes the prereg's promotion rule against base, and the lower bound of the 95% paired bootstrap CI of QLoRA minus LoRA execution accuracy is at least -2 points; OD-9 (a) the time to a trailing 50-step mean loss at or below 0.2125, reported, not judged; OD-10 (a) before the 2026-12-12 reset if the build and the pre-run review are done in time, otherwise first thing the next week.
**Note on quota (the orchestrator's, for the record):** the owner has since removed inference-bench's 20 h priority cap (inference-bench D-14) and asked to use the full 30 h weekly quota; the orchestrator schedules each session against `kaggle quota`. So spec.md's "about 10 h left after inference-bench's 20 h" no longer holds; the hours left are whatever `kaggle quota` shows.
**Where it shows:** docs/prereg.md, "Amendment 2: N4.1 LoRA vs QLoRA" (every slot filled from these answers; docs/prereg-n41-draft.md is removed); the guard's "Full fine-tune" slot; the probe (`t2s full-fit`, configs/train/fullfit_0p5b.yaml) and its notebook step.
**Reopen if:** quant-check or the probe cannot run on Kaggle's T4 (then the recipe or the probe goes back to the owner before any other run), or the run cannot start before the reset and the next week's quota is short of the cap.

## D-19: N4.1 full fine-tune memory-fit probe: one forward, backward and AdamW step, fits or does not fit, nothing saved (N4.1)

**Date:** 2026-12-10 · **Decided by:** builder (N4.1), engineering call, building the owner's OD-1 (b) (D-18). The owner's answer sets what is probed (Qwen2.5-0.5B loaded for full training, one forward and backward pass on the longest batch) and that it is reported, not judged; this record is how.

**Context:** the PRD includes a full fine-tune "only if it fits on the free GPUs". A full fine-tune's memory is the weights, their gradients, the optimizer's state and the activations. AdamW allocates its two state tensors per weight at its first step, so a forward and backward pass alone leaves out about a third of the memory a real first step needs (for 0.5B parameters in fp32: about 1.9 GiB of weights, 1.9 GiB of gradients, 3.7 GiB of AdamW state).
**Decision:**
- **Config:** configs/train/fullfit_0p5b.yaml is `base: lora_1gpu.yaml` (N2.1's train settings: micro-batch 8, sequence length 512, fp16 autocast, non-reentrant gradient checkpointing, the seed, the data) with `method: full`, `lora: null`, Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775 (the revision inference-bench pinned from the Hub API) in `dtype: float32`, and a `full` block that sets the optimizer explicitly (L-9). `t2s.train.load_config` still refuses `method: full`: the probe has its own loader, and no full fine-tune can be trained by mistake.
- **Probe (`t2s full-fit`):** on the GPU, the model loaded in fp32 with every weight trainable; the longest training micro-batch (`train.memory_probe`'s choice of rows); one forward pass in fp16 autocast, one backward pass, and one fused AdamW step at the config's learning rate with no grad scaler, so the step is never skipped on an fp16 overflow and the optimizer state is always allocated. It records the peak allocated memory after the backward pass and after the step, the peak reserved, the device's total, the stage of any CUDA out-of-memory error, the parameter counts and the optimizer state count. It **fits** when all three finish without a CUDA out-of-memory error; an out-of-memory error is a result (fits: false, exit 0), not a failure. Nothing is saved; the model is discarded.
- **Guard:** a measured probe refuses unless the prereg's Amendment 2 is complete (N4.1's checks) and its Full fine-tune slot says "memory-fit probe" and names the config's model and revision, and unless the prepared data is the committed held-out set's. It refuses without CUDA.
- **Notebook and landing:** its own step `full-fit` (15 min budget) after `report`, so a probe failure cannot cost the LoRA-vs-QLoRA results; results/n41/full_fit.json, required unless an earlier step failed, checked against the config at the tag.
**Strongest argument against:** the owner's answer said "one forward and backward pass"; the optimizer step is more than that.
**Why it loses:** without the step the probe answers a question the PRD does not ask (whether activations and gradients fit) and could say "fits" for a fine-tune whose first step runs out of memory. Both peaks are reported, so the forward-and-backward answer is there too. This is flagged for the pre-run review and the owner.
**Settled:** the owner kept the step on 2026-12-10 (D-20), with the two answers reported separately. The probe's AdamW is fused (`fused=True`, as the Trainer's `adamw_torch_fused`), not N2.1's `adamw_torch` (torch's foreach implementation): foreach keeps larger temporary buffers during the step, so its peak would be somewhat higher than the probe's.
**Reopen if:** another optimizer is wanted.

## D-20: Keep the probe's AdamW step; report forward+backward and the first optimizer step as two answers (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** the owner, at about 14:00Z, answering the one question of the pre-run review of 76025c3 (READY, no blockers) in the question widget of the orchestrating session; the orchestrator relayed it to the builder word for word, and the builder recorded it. The question and answer, word for word:

- Q: "train-to-serve N4.1's full fine-tune memory probe: you asked for 'one forward and backward pass on the longest batch'. The builder also added one AdamW optimizer step, because the optimizer's memory (about 3.7 GiB for the 0.5B model) is only allocated at the first step. 'Fits' would then mean the first real training step fits. Both answers are reported separately. OK to keep the step?" A: "Keep the step (Recommended)". The option said: "Report two lines: 'forward+backward fits: yes/no' and 'first optimizer step fits: yes/no', with the peak memory for each. The reviewer judged this a faithful reading of 'fits for full training'."

**Decision:** the probe keeps its one AdamW step (D-19). full_fit.json, LANDING.json and the compute-log row give two answers: `fwd_bwd_fits` (forward and backward on the longest micro-batch) with `peak_mem_alloc_mb_fwd_bwd`, and `step_fits` (the first optimizer step, which allocates AdamW's state) with `peak_mem_alloc_mb_step`, and `oom_stage` when either does not fit. `fits` is `step_fits`. If forward and backward do not fit, the step is not reached and `step_fits` is false.
**Where it shows:** src/t2s/fullfit.py, src/t2s/land_n41.py, specs/N4.1-lora-vs-qlora/spec.md. docs/prereg.md is unchanged: its Amendment 2 intro already names the step as the builder's reading (D-19), and this record settles it, so the notebook's pinned sha256 (4a0f6a76…) stays.
**Reopen if:** the probe's step cannot run on the T4 for a reason other than memory.

## D-21: The test gate runs the suite in 4 pytest-xdist workers (N5.1, minor M2)

**Date:** 2026-12-11 · **Decided by:** builder (N5.1), engineering call on the N4.1 verifier's minor M2, flagged for the pre-run review and the engineering manager

**Context:** the N4.1 verifier measured the suite at 229-248 s against the 4-minute limit in every node's criteria; the N5.1 baseline was 243.9 s (1,686 tests). N5.1 adds a few hundred tests, which would push it over. The slowest tests wait on real processes by design (the hung-torchrun kills wait out their budgets and grace, L-19; the notebook end-to-end runs; the CPU DDP pipeline), so they cannot be made faster without testing less, and marking them slow and leaving them out of the gate would drop coverage from every converge.
**Decision:**
- The `tests` gate (harness/gates.tsv), CI and `make test` run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts= -p xdist.plugin -n 4 --dist loadfile`. pytest-xdist 3.8 is in the dev group. Every test still runs, in 4 worker processes; `--dist loadfile` keeps each test file in one worker, so a module fixture (the CPU pipelines, the landing templates) runs once, not once per worker.
- L-8's control holds: plugin autoload stays off and xdist is named with `-p`, the same way inference-bench names pytest-asyncio; tests/test_w01_harness.py builds the pinned command from pyproject.toml (`PLUGINS`), so gates.tsv, CI and the harness test move together, and an unnamed plugin is still refused. `proofs-run` appends `-rs -o addopts= --junitxml=...` to the same command; xdist writes one JUnit report with every case, so the proofs are still checked by name.
- Measured: the same 1,686 tests pass in 75.4 s with `-n 4` (4:04 before), on this 16-core laptop. With N5.1's tests (2,036 in all), `-n 4` alone took 158.8 s, because each worker ran the N5.1 pipeline and landing module fixtures again, and `-n 4 --dist loadfile` 131.1 s.
**Strongest argument against:** tests that share state (a file in the repo, a port, a process name, wall-clock limits under load) can pass alone and fail or flake in parallel, and the gate command is a harness control.
**Why it loses:** the suite passed in full under `-n 4` on every run logged in the N5.1 RUN-STATE; the tests that touch processes use unique markers (uuid) and temp folders, and the mutation harnesses (mutate_n31, mutate_n41, mutate_n51) keep their own serial pytest commands and lock. A flaky test is a test bug, fixed when it shows, not a reason to keep a gate that cannot fit its limit.
**Reopen if:** a test fails only under xdist, or CI's runner has fewer than 4 CPUs and the suite time there passes the limit.

## D-22: N5.1 design: a gate that refuses before it decides, ibench's parts with one mixed-adapter pool, adapters from the earlier kernels' outputs (N5.1)

**Date:** 2026-12-11 · **Decided by:** builder (N5.1), engineering call. The candidates, the bad adapter, the default rule, how the adapters reach Kaggle, the setups, the workload, the levels, requests and repeats, the latency metric, the threshold and where it applies, the failed-request rule and the timing are the owner's (specs/N5.1-promotion-multilora/spec.md, OD-1 to OD-13) and are not decided here. The CPU build follows the recommended option of each OD so it can be tested; an answer that picks another option changes configs/serve/multilora.yaml (and, for options the build does not cover, the code, tests first) before the tag.

**Context:** TS-05 asks for a promotion rule that blocks a bad adapter and a multi-LoRA latency overhead measured with ibench. The prereg already holds the rule and the 20% line (D-2); neither says which adapters, which bad adapter, which latency or at what load. A gate that decides on mismatched inputs (passes from two engines, an adapter that is not the one evaluated) would promote something nobody measured (L-9, L-15, L-17).
**Decision:**
- **Gate (t2s.gate):** promote.py's rule unchanged. Before any decision the gate checks the passes the way N4.1's method report does (rows, order, exclusions, extracted predictions, scores from predictions, one engine and settings, raw template, model and revision) and each adapter's evaluated sha256 against the expected one (candidates: their committed train summaries; the bad adapter: bad_adapter.json, whose source sha256 must be the config's source's). Any failure writes gate.json with `refused: true`, no decision and no default. The bad adapter is never a candidate and never the default; the verdict is PASS only when it is blocked and at least one candidate is promoted. serve_default.json is the only file a serving config reads its default from. gate.py keeps its own copy of the pass checks rather than refactoring methods._eval_problems, whose lines mutate_n41 breaks by text.
- **Bad adapter (`t2s corrupt-adapter`):** the recommended corruption keeps every tensor's name, shape, dtype and Frobenius norm and replaces each LoRA B with seeded Gaussian noise; negated and scaled are built and tested for OD-2 (b) and (c).
- **Serving (t2s.serve):** ibench pinned at v0.4.1 (the newest tag; the modules used are byte-identical to v0.3.0's). EngineSpec, engine_command, EngineServer, send_one, SAMPLING, StopRule, GpuSampler, write_raw and RUN_FIELDS, build and the pandera schemas are ibench's. t2s adds `mixed_closed_loop` (ibench's pool with request i sent to models[i % k]), because ibench's closed loop takes one model name; with one model it sends what ibench's sends (tested). The LoRA flags go through EngineSpec.extra_args, none of which ibench reserves; the engine seed is set explicitly. Each setup is one engine start; every level and repeat is an ibench raw run, written as it finishes. Per-run t2s facts (setup, adapters with sha256, routing, prompts hash) are in serve_runs.jsonl, because ibench's run schema is strict. config_hash is ibench's own (`config_hash(hashed_config(run))` over run.json's fields: per setup and level, shared by repeats, never the port; pre-run review minor 1). A bench never writes over an earlier one. Engine logs go next to the results, never inside them.
- **Report:** p50 (median) and p95 (ibench's quantile formula) pooled over a setup's repeats at a level; overhead p50(setup)/p50(base) - 1; the verdict applies Amendment 3 to multi against base only. A level with a failed request (under the recommended rule), a request that decoded other than max_tokens tokens, or a run ibench stopped early is invalid, and the verdict is then "invalid", never PASS. Any run that is not the plan (missing, wrong cell, level, repeat, model, revision, simulated flag, workload, max_tokens, served models, adapters or routing) makes it "not comparable". No threshold is read from the config.
- **Adapters on Kaggle (t2s.adapters):** found by their path inside their node's zip or unpacked, under /kaggle/input, links not followed; the N2.1 and N3.1 kernels saved the adapter folders next to their zips, so a copy found twice is not refused: each copy is checked, zips first, and the first with the committed sha256 is kept (the others are listed); only the three adapter files are read, under land.py's member rules; kept only when the sha256 is the committed summary's and adapter_config.json names the model, rank and targets. Nothing is pinned to a zip sha256 that is not recorded (N2.1's zip has none).
- **Guard:** `## Amendment 3` with 16 slots; every measured N5.1 command (`generate --prereg n51`, gate, corrupt-adapter, adapters-fetch, serve-bench, serve-report) refuses until every slot is filled, parses, and agrees with configs/serve/multilora.yaml. The amendment is a draft (docs/prereg-n51-draft.md) until the owner answers.
- **Landing:** D-10's zip rules with N5.1's layout (raw run ids from serve.RUN_ID only); provenance, the serving config, the train config and the candidates' summaries from the tag; gate.json and serving.json recomputed; every raw run through ibench's build and checked as a measured vLLM run on a T4 at the tag's commit.
**Strongest argument against:** a t2s-side pool is a second load generator next to ibench's, against the rule that shared code comes from ibench.
**Why it loses:** it is 40 lines that call ibench's request function and return ibench's result type, and a test pins that it sends exactly what ibench's pool sends for one model. Adding a per-prompt model to ibench is a change to another repo, outside this node; when ibench has it, the pool is replaced by a pin bump.
**Reopen if:** the owner's answers pick an option the build does not cover (OD-5 c retraining, OD-6 c base on the LoRA engine, OD-7 b synthetic prompts), or the GPU shows vLLM 0.34.0's server cannot serve three adapters on a T4.

## D-23: N5.1 runs the recommended gate and serving plan, with the 20% applied at every level (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** the owner, at about 21:00Z, before any measured N5.1 run, answering N5.1's open decisions (specs/N5.1-promotion-multilora/spec.md, OD-1 to OD-13) in the question widget of the orchestrating session; the orchestrator relayed the answers to the builder word for word, and the builder recorded them. The owner's words:

1. N5.1 setup (OD-1 to OD-10 and OD-12): "Accept all (Recommended)".
2. OD-11, the threshold and where it applies: "20%, at every level (Recommended)".
3. OD-13, when: "This week, after review (Recommended)".

**Decision (the orchestrator's reading of those answers, not the owner's words):** OD-1 (a) candidates N2.1 run-a, N3.1 run-2gpu and N4.1 run-qlora; OD-2 (a) the bad adapter is run-a's with every LoRA B replaced by seeded noise (seed 0) of the same norm; OD-3 (a) only its recipe is published, no weights zipped; OD-4 (a) the default is the promoted candidate with the highest execution accuracy; OD-5 (a) the adapters reach Kaggle as the N2.1, N3.1 and N4.1 kernels' saved outputs attached as inputs, falling back to (b) a private Kaggle dataset of the same zips; OD-6 (a) setups base, single (run-a), multi (run-a, run-2gpu, run-qlora) and base-again; OD-7 (a) the held-out prompts in committed order, 64 output tokens, greedy, ignore_eos; OD-8 (a) concurrency 1, 4 and 16; OD-9 (a) 64 measured and 8 warm-up requests per level, 3 repeats; OD-10 (a) end-to-end p50 pooled over the repeats is judged, the rest reported; OD-11 multi-LoRA adds at most 20% to that p50 against base, at every level; OD-12 (a) a level with any failed request is invalid; OD-13 (a) one free Kaggle session this week, after a READY pre-run review and when `kaggle quota` covers the 5.92 h cap (about 1.1-1.7 h expected).
**Where it shows:** docs/prereg.md, "Amendment 3: N5.1 promotion gate and multi-LoRA serving" (every slot filled from these answers; docs/prereg-n51-draft.md is removed); configs/serve/multilora.yaml is unchanged (it already held the recommended options); the notebook's `PREREG_SHA256` now pins the committed prereg.
**Reopen if:** the pre-run review or the GPU shows a recommended option cannot run on Kaggle's T4 (then that option goes back to the owner before any run), or the earlier kernels' outputs cannot be mounted and the fallback dataset is needed (an orchestrator step, recorded in RUN-STATE).

## D-24: N6.1 design: a dashboard that traces every number, a whole-number check with rounding for the docs, and the page rules as tests (N6.1)

**Date:** 2026-12-11 · **Decided by:** builder (N6.1), engineering call; the page rules are the owner's (2026-12-11, relayed by the orchestrator) and are not decided here.

**Context:** TS-06 asks for a Pages dashboard, README, walkthrough GIF, diagrams and portfolio.yml, and CLAUDE.md says every number traces to results/. The Tech Spec has `site.py` reuse ibench's dashboard components, but ibench (pinned at v0.4.1, its newest tag) has no site or dashboard module. gpu-cluster-scheduler's N6.1 solved the same problem with a static page whose numbers each name their file and pointer, and a docs check that matches whole numbers in committed files. Its results are mostly rounded values; train-to-serve's are full-precision floats (0.849269638723963), so an exact whole-number match would source almost nothing.
**Decision:**
- **Dashboard (t2s.site):** one static `site/index.html`, no script, font or request, built from git-tracked files under results/ and docs/compute-log.md only. Every number sits in an element with `data-src`, `data-ptr`, `data-fmt` (and `data-agg`, `data-scale`); identifiers are in `<code>`. tests/test_n61_site.py resolves each one with its own reader and fails on any other digit; charts carry their scale so a test re-derives each series. The run filters are checkboxes and CSS `:has()`. The builder is written here, after gpu-cluster-scheduler's, not copied, and not added to ibench: moving it into ibench is a change to another repo, outside this node. When ibench has dashboard components, t2s.site moves to them with a pin bump.
- **Docs number check (tests/test_n61_docs.py):** a number in the README, case study, how-i-built-it.md, walkthrough.md or portfolio.yml is sourced only if it equals a numeric value in a committed results/**/*.json file or a number in the compute log, rounded to the decimals shown (a percent also as a ratio times 100), and only as a whole number: 48.1 is not sourced by 548.1, 0.848 is not sourced by 0.849. Per-row and per-request .jsonl files and row-id lists are left out, because with millions of values they would source almost anything; the changelog, decisions and lessons are not sources. Small counts 0 to 6 are not checked. Identifiers (node, decision and lesson ids, run ids, versions, dates, hashes, letter-digit names) are removed first.
- **Diagrams (t2s.diagrams):** system-design.svg (first in the README and the page; solid = built and tested here on Kaggle T4s, dashed = not built), architecture.svg ("How the experiment is built") and dataflow.svg, generated from code, checked against a fresh build, with no ids, commands, module names or repo paths in their visible text.
- **The owner's page rules as tests (tests/test_n61_page.py):** one block per rule; each was broken once and caught (RUN-STATE).
- **Pages (.github/workflows/pages.yml):** deploys the committed `site/` as it is, no build step; enabling Pages is the owner's setting.
- **Walkthrough:** frames drawn with Pillow (outside the repo's environment) from captured CPU output and dashboard screenshots; the smoke run's measured values are hidden because they are not results.
**Strongest argument against:** rounding matches let a number pass if any committed value happens to round to it, so a wrong number can be sourced by coincidence.
**Why it loses:** the corpus is summary files only (about a hundred JSON files), the match is to the decimals shown and on the whole number, and a test shows invented values (12.34, 0.8512, +142.0%, 7,777, $3.91) are caught in the real corpus. The dashboard, where most numbers live, does not rely on it: each number there names its exact source.
**Reopen if:** a verifier finds an invented number the check passes, or ibench publishes dashboard components.
**Reopened 2026-12-11 (N6.1 verifier, minor 1):** the trigger was met. The check compared absolute values, so a sign flip passed ("+0.70" for -0.70), and unrelated summary values sourced numbers by coincidence ("0.84", "0.09", "2.75", "38.4%"). Changes, tests first: the match is sign-aware (a shown "+x" needs a positive value, "-x" a negative one, an unsigned number either, zero any); every number of the "what the results show" line, the headline and the metrics is tied to its named field and compared in order; each eval, improvement and evidence item that links one results file may quote only numbers from that file. The generic check still covers the rest of the prose, as a backstop. Tests carry the verifier's examples.

## Owner-written decisions

The owner writes these entries in the owner's own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why LoRA vs QLoRA vs full fine-tuning, with the measured memory and quality
- [ ] what FSDP / ZeRO shard, and why 2 GPUs fall short of 2x
- [ ] how multi-LoRA serving shares one base model, and what it costs
- [ ] why the promotion rule is set where it is
- [ ] what changes at 8 GPUs and at 70B parameters.

## D-25: GitHub Pages for the dashboard (owner, 2026-12-11)

**Date:** 2026-12-11 · **Decided by:** the owner, in the orchestrator's question widget.
**Context:** N6.1 commits a static dashboard (`site/`) and a GitHub Actions workflow that deploys it. Pages must be switched on for the repo, which is a repo setting.
**Owner's answer, word for word:** "Enable Pages (Recommended)".
- Earlier, on 2026-12-10, for the sibling repo gpu-cluster-scheduler, the owner chose "Actions workflow (Recommended)" after being told that Actions and Pages are free on a public repo.
**Decision:** the orchestrator sets the repo's Pages source to GitHub Actions before the N6.1 push. The workflow then publishes `site/` at https://biplob819.github.io/train-to-serve/.
**Reopen if:** the owner turns Pages off.


## D-26: two diagrams for two audiences, and the AI builds category (owner, 2026-12-11)

**Date:** 2026-12-11 · **Decided by:** the owner, reviewing the live portfolio page.
**Owner's words:** "The system design and architecture diagram looks similar. Arch diagram audience is Tech. System design is for PM and AU architect. Also make them part of the AI builds category - cards within them just like other AI builds." ("AU architect" is read as "AI architect".)
**Decision:**
- The system design is the decision view for a PM or AI architect: the job to be done, how to train, how to know it is better and how to serve, the trade-off and outcome of each in words from the published results, and what a larger deployment would add. No library names, versions or files.
- The architecture is the build view for engineers, "How Train to Serve is built": components by boundary, interfaces, data and the versions the repo pins.
- Their visible content words overlap at a Jaccard index under 0.15 (0.259 when the owner found them similar; 0.148 between the architecture and data flow diagrams, which read as different). The data flow diagram is unchanged.
- portfolio.yml `kind` is `case-study`, which the Portfolio Site shows as an "AI build" card with the other AI builds; it was `open-source`. The site's schema needs nothing more for that kind.
- The diagram's not-built lane is headed "What a larger deployment would add", not "production", because the page rule against implying production scale (tests/test_n61_page.py) still holds.
**Reopen if:** the owner asks for another split or category.

# Changelog

<!-- One entry per node, tagged with the node id: the records gate looks for [<node>]. -->

## [W0.1] Repository and harness

- Build Harness installed: graph, catalog, gates, specs, decisions and lessons.
- 2026-12-05: PRD, Tech Spec, build graph seeded from the Tech Spec milestones, prereg template, Apache-2.0 licence and project docs.
- 2026-12-05: Prereg thresholds set by the owner. Tests for the harness self-tests, the pre-push hook, a clean secret scan, CI running ruff and pytest, and an unconditional prereg check (carried over from inference-bench, L-2).
- 2026-12-05: L-4: the hook test now requires a runnable hook; new `proofs-run` gate fails runtime-skipped proofs; prereg pattern widened; CI checked for `shell:`/`PYTEST_ADDOPTS`; PRDs quote prereg values; DATA_CARD filled from the owner's data choices.
- 2026-12-05: L-5: the hook test runs the real hook; proofs-run overrides addopts and counts passes; the owner's thresholds are checked verbatim in prereg and PRD; LICENSE pinned; data-card rows need https, a known licence and no weights; CI bans GITHUB_ENV/defaults.
- 2026-12-05: L-6: proofs-run checks each cited test by name (JUnit); test command pinned to `-c pyproject.toml -o addopts=`; exact CI steps; exact licences.
- 2026-12-05: L-7: `conftest` gate pins every conftest.py by sha256; CI `runs-on` pinned; stricter licence notes.
- 2026-12-05: L-8: pytest plugin autoload off in every test command; pytest11 entry points banned.
- 2026-12-05: L-9 (pre-run review of GPU nodes; engine features set explicitly).

## [N1.1] CPU smoke pipeline

- 2026-12-05: `t2s` package: data prep (eval filter, seeded split, data hash, manifest), sandboxed SQLite runner, execution-accuracy and valid-SQL scorer, pre-registered promotion rule with a seeded paired bootstrap, append-only SQLite run registry, LoRA training through the HF Trainer, `python -m t2s prep|train|smoke`, Makefile (`prep`, `smoke`, `test`, `lint`).
- CPU smoke: 2 LoRA steps on a tiny, locally built, random Qwen2-architecture model; adapter checkpoint, registry rows (`simulated = true`) and eval scores, in about 3 seconds with no network. Tests use a hand-written 22-row fixture.
- Real prep at revision 740ab236: 4,548 of 5,851 test rows kept (gold SQL and context run in SQLite); manifest in results/data/gretel_manifest.json; DATA_CARD updated (superseded by the D-7 filter below).
- Decisions D-3 (CPU torch on Linux, CI unchanged), D-4 (how execution accuracy and valid SQL are computed), D-5 (smoke design). TS-01 proofs cited; row left `building` for the verifier.
- 2026-12-05 (verifier FAIL, fixed): sandbox rebuilt as an allow-list (no pragmas, temp objects, extensions or file functions) with a wall-clock deadline, a cap on LIKE/GLOB pattern length, page, heap and fetch caps; end state now compares column affinity, constraints, index keys and trigger SQL; ORDER BY detection ignores literals and comments; registry blocks REPLACE/UPSERT and the database enforces `simulated`; quality table carries ibench's QUALITY columns; training stack moved to the `train` group with docs/kaggle.md (D-3 amended); owner's D-7 (drop empty/all-NULL query results) in prereg and prep: 3,712 rows kept, trivial baselines 4.50 / 3.58; dataset revision pinned in configs/task.yaml. Registry schema version 2, refused on mismatch. L-10: mutation runs disable bytecode caching.
- 2026-12-06: owner's D-8: the held-out set also drops data-changing rows whose gold SQL leaves the database unchanged (prereg, prep, test). Real prep: 3,579 kept; trivial baselines `SELECT 1 WHERE 0` 0.0, `SELECT 1` 4.67 (real answers of 1).

## [N2.1] 1-GPU LoRA baseline (built to the measured run; the Kaggle run is pending)
- Pre-run review fixes: `t2s vllm-smoke` before training (a zero adapter must change no output, a seeded random rank-16 adapter must change at least one); no HF fallback on Kaggle; process-group kills; failed steps recorded in session.json and still zipped; no silent CPU run; device-scoped GPU samples; git sha ignores untracked files.
- 2026-12-06: training path for Qwen2.5-1.5B-Instruct on one T4 (configs/train/lora_1gpu.yaml): float16 base with float32 LoRA weights, fp16 mixed precision, sdpa attention, gradient checkpointing, seeded LoRA init; memory probe, non-finite-loss stop and a projected-time budget guard; per-run summary (wall time, tokens/s, peak GPU memory), loss curve and 1 Hz GPU samples in ibench's columns.
- `t2s generate` (vLLM with every setting explicit, or batched HF greedy), `t2s score` (shared gold outcomes, exclusions, by-type scores, promotion rule, repeatability, quality rows), `t2s bundle` (refuses weights), `t2s prep --eval-ids-from` (held-out set pinned to the committed manifest), `t2s gold-timing`.
- N1.1 open items closed: a failing or timed-out gold is a recorded exclusion; gold timing recorded (laptop: p50 0.17 ms, p99 0.38 ms, max 71 ms against the 2 s limit); end state compares foreign keys and CHECK constraints (scorer `t2s-eval-2`; real prep hash unchanged).
- Measured-run guard (prereg filled, committed data hash) on train, generate and score.
- Kaggle notebook notebooks/kaggle/n21_lora_1gpu.ipynb, pinned to tag `t2s-n21-v1`, with a time budget per step.
- `check_results` recomputes every committed number from the per-row flags; TS-02's contract proof skips until the measured run is committed. D-9.
- 2026-12-07: `t2s land` (D-10): the owner's Kaggle results zip is treated as untrusted (path, symlink, size, layout and weight checks, hand extraction into a fresh temp folder), validated against the contract and provenance (tag commit, prereg, hashes, T4, driver, smoke, 1 Hz GPU samples), landed in results/n21 never over an existing run (a failed run lands labelled partial), with the compute-log row drafted and the next commands printed; `make land ZIP=...`.
- 2026-12-07: lessons L-12 to L-15 carried over from gpu-cluster-scheduler and applied (audit in RUN-STATE): decision numbers and the laptop gold timing are found in committed files (results/data/gold_timing_laptop.json), the spec states and a test pins what each per-row metric does on a timeout, error or cut-off prediction, and one test per key covers the weight suffixes, prereg slot kinds, required result files, generation passes and smoke failure kinds.

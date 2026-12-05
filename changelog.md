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

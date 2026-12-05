# N1.1 run state

**Now:** verifier findings fixed; converge PASS; TS-01 stays `building` until the verifier re-check. Next: verifier re-check, then N2.1 (pre-run review first, L-9).

## History
- 2026-12-05: spec written; node started (GO, baseline fd5084f).
- 2026-12-05: tests first, then `src/t2s/`; CPU torch on Linux (D-3); real prep; mutation checks; D-3, D-4, D-5; committed 9d79c68.
- 2026-12-05: owner answered the open questions in D-6 (valid SQLite = prepares against the row's schema; data-changing rows stay).
- 2026-12-05: verifier FAIL. Fixed, each with a failing test first:
  1. Sandbox hang: long LIKE/GLOB patterns inside one VM step. Fix: pattern cap, 100 KB value cap, wall-clock deadline (progress handler plus interrupt timer).
  2. Memory: page cap, temp storage in memory, process-wide SQLite heap limit, caps on fetched rows and bytes.
  3. Pragmas, temp objects, extensions and file functions: now an allow-list authorizer.
  4. Registry: REPLACE/UPSERT rewrote rows. Fix: BEFORE INSERT key triggers; the database enforces `simulated`.
  5. Packaging: the training stack moved to the `train` group, docs/kaggle.md written, D-3 amended.
  6. Owner's D-7 (drop query rows with an empty or all-NULL gold result): in the prereg, prep and manifest; trivial baselines reported. Real prep re-run: 3,712 kept.
  7. End state compares column affinity, constraints, index keys and trigger SQL.
  8. Minor fixes: ORDER BY detection ignores literals and comments; row-order test added; dataset revision pinned; quality table carries ibench's QUALITY columns (D-5 amended).
- 2026-12-05: a real-data check found that the stricter authorizer refused ALTER TABLE DROP COLUMN / RENAME, which touch the temp schema table internally. Fixed with test cases: only that table may be read or rewritten.

- 2026-12-06: owner's D-8: no-op changes dropped from the held-out set (prereg, prep, test). Real prep: 3,579 kept; `SELECT 1 WHERE 0` 0.0, `SELECT 1` 4.67 (167 real answers of 1).

## Open questions for the owner
- None.

## Verification (2026-12-06)
- Verifier round 1 (9d79c68): FAIL. Findings: the sandbox could hang (long LIKE), run out of memory, or run pragmas; the registry's append-only rule was bypassable with INSERT OR REPLACE; the D-3 torch source would break Kaggle; end state compared names only; the do-nothing query floor was 16% (owner: D-7, then D-8).
- Builder fixes in f4e1910 and 8c83a81.
- Verifier round 2 (8c83a81): PASS. 18 new mutations all caught; the hang and memory probes stop at the caps; Kaggle's CUDA torch is safe from `pip install -e .`.
- Open (fold into N2.1): end state ignores CHECK and foreign-key constraints (no eval row uses them today); the 2 s wall-clock limit is machine-speed dependent, and a gold query timing out raises ValueError. Record gold timings on the Kaggle CPU, and make a gold timeout a recorded exclusion rather than a crash.
- TS-01 flipped green; converge N1.1 PASS.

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

## Open questions for the owner
- None blocking. For information (D-4): 133 kept data-changing rows have gold SQL that changes nothing (for example a DELETE that matches no row). Any no-op prediction matches them, which is the 3.58-point `SELECT 1 WHERE 0` baseline. D-6 keeps them; drop them only if the owner says so.

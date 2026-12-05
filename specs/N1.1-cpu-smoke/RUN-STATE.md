# N1.1 run state

**Now:** built; converge PASS; TS-01 stays `building` until the verifier pass. Next: verifier, then N2.1 (pre-run review first, L-9).

## History
- 2026-12-05: spec written; node started (GO, baseline fd5084f).
- 2026-12-05: tests written first (data, scorer and sandbox, promotion truth table, registry, end-to-end smoke), then `src/t2s/`. Dependencies added with `uv add`; Linux gets CPU torch (D-3).
- 2026-12-05: real prep against the Hub dataset: 4,548 of 5,851 test rows kept. The real eval set held CREATE VIEW/INDEX gold SQL and a view over a dropped table, which the first end-state comparison missed or crashed on; both now have hand-made test cases and are fixed (D-4). Gold scored against itself: 100/100 on all 4,548 rows.
- 2026-12-05: mutation checks: 39 deliberate breaks across the code under every proof (7 logical, 8 contract, 5 safety, 19 for the other N1.1 tests), each confirmed to fail its test and restored byte-for-byte.
- 2026-12-05: D-3, D-4, D-5 recorded; changelog [N1.1]; catalog proof cell filled.

## Open questions for the owner
1. D-4: the prereg guard counts outputs that "parse as valid SQLite". The build reads that as "compiles against the row's schema" (unknown tables or columns count as invalid). Keep that, or count syntax only?
2. The filtered eval set keeps 495 data-changing and 26 data-definition rows, because the prereg filter is "gold SQL runs in SQLite". They are scored by end state (D-4). Keep them, or restrict the eval set to query rows (that would be a prereg change, before any measured run)?

## Harness note
- `node_start.py --mark-building` rewrites catalog.tsv through `csv.writer`, which wraps every proof cell that holds a `"` in quotes and doubles the inner quotes. It parses back the same, but the file becomes hard to read. The quoting was reverted by hand here; the harness itself is unchanged.

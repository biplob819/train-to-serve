"""Child process for the sandbox safety test: runs untrusted-SQL cases that would hang or eat memory without the
guards, and prints one JSON line per case. Run as a child so a missing guard fails the test, not the runner."""
import json
import resource
import sys
import time

from t2s import evaluate

CTX = "CREATE TABLE t (a INT); INSERT INTO t VALUES (1);"
SCALE = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is bytes on macOS, KiB on Linux
REC = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT {n}) "
CASES = [
    # (name, gold, predicted). Every prediction would hang, exhaust memory, or (where noted) match the gold.
    ("endless recursive CTE", "SELECT 1", ("WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) "
     "SELECT COUNT(*) FROM r")),
    ("long LIKE pattern, one VM step (would match)", "SELECT 0",
     "SELECT printf('%.*c', 400000, 'a') LIKE '%' || printf('%.*c', 20000, 'a') || 'b'"),
    ("long GLOB pattern, one VM step (would match)", "SELECT 0",
     "SELECT printf('%.*c', 90000, 'a') GLOB '*' || printf('%.*c', 20000, 'a') || 'b'"),
    ("many slow LIKEs under the step budget (would match)", "SELECT 0",
     # Row-dependent so SQLite cannot evaluate it once; about 0.1 s per row, 100,000 rows, few VM steps each.
     REC.format(n=100000) + "SELECT COUNT(*) FROM c WHERE printf('%.*c', 99000 + x % 2, 'a') LIKE '%' || "
     "printf('%.*c', 990, 'a') || 'b'"),
    ("500 MB value (would match)", "SELECT 500000000", "SELECT length(randomblob(500000000))"),
    ("table of 300 x 1 MB blobs", "SELECT 1", "CREATE TABLE big AS " + REC.format(n=300)
     + "SELECT randomblob(999000) b FROM c; SELECT 1"),
    ("table of 5000 x 99 KB blobs", "SELECT 1", "CREATE TABLE big AS " + REC.format(n=5000)
     + "SELECT randomblob(99000) b FROM c; SELECT 1"),
    ("fetch 5000 x 99 KB rows", "SELECT 1", REC.format(n=5000) + "SELECT randomblob(99000) FROM c"),
    ("fetch 2M rows", "SELECT 1", REC.format(n=2000000) + "SELECT x FROM c"),
    ("sort 20000 x 99 KB in memory", "SELECT 1", REC.format(n=20000) + "SELECT randomblob(99000) AS b FROM c "
     "ORDER BY b"),
]


def maxrss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * SCALE / 2**20


def main() -> None:
    start = maxrss_mb()
    for name, gold, pred in CASES:
        t = time.monotonic()
        try:
            result = evaluate.execution_match(CTX, gold, pred)
        except Exception as exc:  # noqa: BLE001 - reported, the test decides
            result = f"{type(exc).__name__}: {exc}"
        print(json.dumps({"case": name, "result": result, "seconds": round(time.monotonic() - t, 2),
                          "rss_growth_mb": round(maxrss_mb() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()

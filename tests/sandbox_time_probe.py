"""Child process: each time limit of the sandbox must stop a query on its own (the others switched off).

argv[1] is the limit left on: steps | deadline | timer. Prints the seconds it took, or hangs if the limit is broken.
"""
import sys
import time

from t2s import sqlrun

ENDLESS = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"
# About 0.1 s per row and few VM steps per row: only a clock stops it.
SLOW = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 100000) SELECT COUNT(*) FROM c "
        "WHERE printf('%.*c', 99000 + x % 2, 'a') LIKE '%' || printf('%.*c', 990, 'a') || 'b'")


def main(layer: str) -> None:
    con = sqlrun.connect(wall_seconds=600 if layer == "steps" else 1.0)
    if layer in ("steps", "deadline"):
        con.timer.cancel()  # no interrupt timer
    if layer == "timer":
        con.set_progress_handler(None, 0)  # no step budget, no deadline check
    t = time.monotonic()
    try:
        sqlrun.run(con, ENDLESS if layer == "steps" else SLOW)
        print("finished")
    except sqlrun.SqlError:
        print(round(time.monotonic() - t, 2))


if __name__ == "__main__":
    main(sys.argv[1])

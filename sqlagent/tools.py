"""The agent's tools: read-only SQL against one SQLite database, with a time limit and a row cap."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

MAX_ROWS = 30          # rows shown to the model per query
TIME_LIMIT_S = 20.0    # queries that run longer are cancelled


class ReadOnlyDB:
    def __init__(self, path: Path, time_limit: float = TIME_LIMIT_S):
        # mode=ro makes SQLite itself refuse writes; the keyword check below just gives a clearer message
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.time_limit = time_limit

    def close(self):
        self.con.close()

    def _run(self, sql: str):
        deadline = time.monotonic() + self.time_limit
        self.con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = self.con.execute(sql)
            return [d[0] for d in (cur.description or [])], cur.fetchall()
        finally:
            self.con.set_progress_handler(None, 0)

    def execute(self, sql: str):
        """Full result for scoring. Raises sqlite3.Error on failure or timeout."""
        return self._run(sql)[1]

    # ---- tools exposed to the model; each returns a short string ----
    def list_tables(self) -> str:
        names = [r[0] for r in self.con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return ", ".join(names)

    def describe_table(self, table: str) -> str:
        row = self.con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if row is None:
            return f"error: no table named {table!r}. Tables: {self.list_tables()}"
        cols, rows = self._run(f'SELECT * FROM "{table}" LIMIT 3')
        return f"{row[0]}\n-- 3 example rows {cols}: {rows!r}"[:3000]

    def run_sql(self, sql: str) -> str:
        first = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        if first not in {"SELECT", "WITH"}:
            return "error: only SELECT / WITH queries are allowed"
        try:
            cols, rows = self._run(sql)
        except sqlite3.Error as e:
            return f"error: {e}"
        more = f"\n... {len(rows) - MAX_ROWS} more rows" if len(rows) > MAX_ROWS else ""
        return f"columns: {cols}\nrows ({len(rows)}): {rows[:MAX_ROWS]!r}{more}"[:4000]


def same_result(pred_rows, gold_rows) -> bool:
    """BIRD's execution-accuracy rule: the two results hold the same set of rows."""
    return set(map(tuple, pred_rows)) == set(map(tuple, gold_rows))

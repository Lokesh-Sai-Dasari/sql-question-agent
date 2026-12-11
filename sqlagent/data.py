"""Download and load the BIRD text-to-SQL dev set (real questions over 11 real SQLite databases)."""
from __future__ import annotations

import json
import os
import random
import sqlite3
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BIRD_DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"


@dataclass
class Question:
    qid: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str


def ensure_data(root: Path) -> Path:
    """Return the folder holding dev.json and dev_databases/, downloading and unpacking if needed."""
    root.mkdir(parents=True, exist_ok=True)
    dev_dir = next((p.parent for p in root.rglob("dev.json")), None)
    if dev_dir is not None and any(dev_dir.rglob("*.sqlite")):
        return dev_dir
    zpath = root / "dev.zip"
    if not zpath.exists() or zpath.stat().st_size < 300_000_000:
        print(f"downloading {BIRD_DEV_URL} ...", flush=True)
        urllib.request.urlretrieve(BIRD_DEV_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root)
    dev_dir = next(p.parent for p in root.rglob("dev.json"))
    inner = next(dev_dir.rglob("dev_databases.zip"), None)
    if inner is not None:
        with zipfile.ZipFile(inner) as z:
            z.extractall(dev_dir)
        inner.unlink()
    return dev_dir


def db_path(dev_dir: Path, db_id: str) -> Path:
    return next(dev_dir.rglob(f"dev_databases/{db_id}/{db_id}.sqlite"))


def load_questions(dev_dir: Path, limit: int | None = None, seed: int = 0) -> list[Question]:
    rows = json.loads((dev_dir / "dev.json").read_text(encoding="utf-8"))
    qs = [Question(r.get("question_id", i), r["db_id"], r["question"], r.get("evidence", ""),
                   r["SQL"], r.get("difficulty", "unknown")) for i, r in enumerate(rows)]
    if limit and limit < len(qs):
        # fixed random sample, so every method sees exactly the same questions
        qs = random.Random(seed).sample(qs, limit)
        qs.sort(key=lambda q: q.qid)
    return qs


def schema_text(path: Path, sample_rows: int = 0) -> str:
    """CREATE TABLE statements for a database, optionally with a few example rows each."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        out = []
        for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"):
            out.append(sql.strip() + ";")
            if sample_rows:
                cur = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}')
                out.append(f"-- example rows: {cur.fetchall()!r}"[:600])
        return "\n".join(out)
    finally:
        con.close()


def default_root() -> Path:
    return Path(os.environ.get("BIRD_DIR", Path(__file__).resolve().parent.parent / "data"))

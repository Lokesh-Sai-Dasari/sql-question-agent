"""Score one-shot SQL against the tool-using agent on BIRD dev questions.

  python run_eval.py --smoke                       # 10 questions, local Ollama model
  python run_eval.py --limit 0 --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from sqlagent import agent as A
from sqlagent.data import db_path, default_root, ensure_data, load_questions, schema_text
from sqlagent.tools import ReadOnlyDB, same_result


def score_one(q, method, client, model, dev_dir, schemas, gold_cache):
    path = db_path(dev_dir, q.db_id)
    db = ReadOnlyDB(path)
    try:
        if q.qid not in gold_cache:
            gold_cache[q.qid] = ReadOnlyDB(path, time_limit=60).execute(q.gold_sql)
        try:
            if method == "one_shot":
                ans = A.one_shot(client, model, q.question, q.evidence, schemas[q.db_id])
            else:
                ans = A.agent(client, model, q.question, q.evidence, schemas[q.db_id], db)
            err = ""
        except Exception as e:  # a broken model reply counts as a wrong answer, not a crash
            ans, err = A.Answer(sql=""), f"model: {e}"
        try:
            correct = bool(ans.sql) and same_result(db.execute(ans.sql), gold_cache[q.qid])
        except Exception as e:
            correct, err = False, err or f"sql: {e}"
        return {"qid": q.qid, "db": q.db_id, "difficulty": q.difficulty, "method": method, "correct": correct,
                "sql": ans.sql, "gold": q.gold_sql, "steps": ans.steps, "seconds": round(ans.seconds, 3),
                "prompt_tokens": ans.prompt_tokens, "completion_tokens": ans.completion_tokens,
                "error": err, "trace": ans.trace}
    finally:
        db.close()


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["difficulty"]].append(r["correct"])
    return {
        "n": len(rows),
        "accuracy": round(100 * sum(r["correct"] for r in rows) / max(1, len(rows)), 1),
        "by_difficulty": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by.items())},
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2) if rows else 0,
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2) if rows else 0,
        "mean_tokens": round(statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows)) if rows else 0,
        "invalid_sql": sum(1 for r in rows if r["error"].startswith("sql")),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("MODEL", "qwen2.5:1.5b"))
    ap.add_argument("--limit", type=int, default=300, help="questions to sample (0 = all 1,534)")
    ap.add_argument("--methods", default="one_shot,agent")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="10 questions, 2 workers")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    if a.smoke:
        a.limit, a.workers = 10, 2

    dev_dir = ensure_data(default_root())
    qs = load_questions(dev_dir, a.limit or None)
    schemas = {db: schema_text(db_path(dev_dir, db)) for db in {q.db_id for q in qs}}
    client = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"), timeout=300)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    gold_cache: dict = {}
    skipped = []
    for q in qs:  # gold answers once, up front, so method timings are not polluted
        gdb = ReadOnlyDB(db_path(dev_dir, q.db_id), time_limit=120)
        try:
            gold_cache[q.qid] = gdb.execute(q.gold_sql)
        except sqlite3.Error as e:  # a reference query that fails or runs past 120 s cannot be scored against
            skipped.append({"qid": q.qid, "db": q.db_id, "error": str(e)})
        finally:
            gdb.close()
    qs = [q for q in qs if q.qid in gold_cache]
    print(f"{len(qs)} questions to score, {len(skipped)} skipped (reference query failed or timed out)", flush=True)

    metrics = {"model": a.model, "questions": len(qs), "skipped_reference_failed": skipped,
               "date": time.strftime("%Y-%m-%d"), "methods": {}}
    results = {}
    for method in a.methods.split(","):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(lambda q: score_one(q, method, client, a.model, dev_dir, schemas, gold_cache), qs))
        results[method] = rows
        with open(out / f"results_{method}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        metrics["methods"][method] = summarize(rows) | {"wall_seconds": round(time.perf_counter() - t0, 1)}
        print(method, json.dumps(metrics["methods"][method]), flush=True)

    if {"one_shot", "agent"} <= results.keys():
        o = {r["qid"]: r["correct"] for r in results["one_shot"]}
        g = {r["qid"]: r["correct"] for r in results["agent"]}
        metrics["agent_fixed"] = sum(1 for k in o if g[k] and not o[k])
        metrics["agent_broke"] = sum(1 for k in o if o[k] and not g[k])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()

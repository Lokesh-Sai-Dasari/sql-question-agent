"""Two ways to answer a question with SQL: one shot, or an agent that can look around and test its query first."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .tools import ReadOnlyDB

SYSTEM = (
    "You answer questions about a SQLite database by writing one SQLite query. "
    "Use only tables and columns that exist. Return exactly the columns the question asks for, nothing extra."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "describe_table", "description": "Show a table's CREATE statement and 3 example rows.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}}},
    {"type": "function", "function": {
        "name": "run_sql", "description": "Run a read-only SELECT query and see up to 30 result rows.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "submit_sql", "description": "Submit the final query that answers the question. Call this once, last.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
]

AGENT_GUIDE = (
    "You have tools. Before submitting, run your query with run_sql and check the result makes sense: "
    "right columns, not empty unless that is the true answer, values in the expected format. If it errors or looks "
    "wrong, inspect tables with describe_table or example values with run_sql, fix the query, and try again. "
    "Finish by calling submit_sql."
)


@dataclass
class Answer:
    sql: str
    steps: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    trace: list = field(default_factory=list)


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text or "", re.S | re.I)
    sql = (m.group(1) if m else (text or "")).strip()
    return sql.rstrip(";").strip()


def looks_like_sql(sql: str) -> bool:
    return bool(sql) and sql.lstrip().split(None, 1)[0].upper() in {"SELECT", "WITH"}


def _user_prompt(question: str, evidence: str, schema: str) -> str:
    hint = f"\nHint from the data owner: {evidence}" if evidence else ""
    return f"Database schema:\n{schema}\n\nQuestion: {question}{hint}"


def _usage(resp, ans: Answer):
    u = getattr(resp, "usage", None)
    if u:
        ans.prompt_tokens += u.prompt_tokens or 0
        ans.completion_tokens += u.completion_tokens or 0


def one_shot(client, model: str, question: str, evidence: str, schema: str) -> Answer:
    t0 = time.perf_counter()
    msgs = [{"role": "system", "content": SYSTEM + " Reply with the query in a ```sql block and nothing else."},
            {"role": "user", "content": _user_prompt(question, evidence, schema)}]
    resp = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=512)
    ans = Answer(sql=extract_sql(resp.choices[0].message.content))
    _usage(resp, ans)
    ans.seconds = time.perf_counter() - t0
    return ans


def agent(client, model: str, question: str, evidence: str, schema: str, db: ReadOnlyDB,
          max_steps: int = 8) -> Answer:
    t0 = time.perf_counter()
    msgs = [{"role": "system", "content": SYSTEM + " " + AGENT_GUIDE},
            {"role": "user", "content": _user_prompt(question, evidence, schema)}]
    ans = Answer(sql="", steps=0)
    last_ok_sql = ""
    reminded = False
    for _ in range(max_steps):
        ans.steps += 1
        resp = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS, temperature=0, max_tokens=512)
        _usage(resp, ans)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            text_sql = extract_sql(msg.content)
            ans.trace.append({"final_text": (msg.content or "")[:300]})
            if looks_like_sql(text_sql):
                ans.sql = text_sql  # the model wrote its query as text instead of calling submit_sql
                break
            if not reminded:
                reminded = True  # answered in prose: ask once for a query, then give up
                msgs.append({"role": "assistant", "content": msg.content or ""})
                msgs.append({"role": "user", "content": "Answer with a query: call submit_sql with your best SQL."})
                continue
            ans.sql = last_ok_sql
            break
        msgs.append({"role": "assistant", "content": msg.content or "",
                     "tool_calls": [{"id": c.id, "type": "function",
                                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                    for c in calls]})
        submitted = None
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            name = c.function.name
            if name == "submit_sql":
                submitted = extract_sql(args.get("sql", ""))
                result = "submitted"
            elif name == "run_sql":
                result = db.run_sql(args.get("sql", ""))
                if not result.startswith("error"):
                    last_ok_sql = extract_sql(args.get("sql", ""))
            elif name == "describe_table":
                result = db.describe_table(args.get("table", ""))
            else:
                result = f"error: unknown tool {name}"
            ans.trace.append({"tool": name, "args": args, "result": result[:300]})
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": result})
        if submitted is not None:
            ans.sql = submitted
            break
    else:
        ans.sql = last_ok_sql  # ran out of steps: fall back to the last query that ran
    ans.seconds = time.perf_counter() - t0
    return ans

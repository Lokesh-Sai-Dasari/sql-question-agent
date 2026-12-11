import sqlite3
from types import SimpleNamespace as NS

import pytest

from sqlagent import agent as A
from sqlagent.tools import ReadOnlyDB, same_result


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "shop.sqlite"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE orders(id INTEGER, city TEXT, amount REAL);"
                      "INSERT INTO orders VALUES (1,'Madison',10),(2,'Seattle',25),(3,'Madison',5);")
    con.commit(); con.close()
    d = ReadOnlyDB(p)
    yield d
    d.close()


def test_read_only_refuses_writes(db):
    assert db.run_sql("DELETE FROM orders").startswith("error")
    with pytest.raises(sqlite3.OperationalError):
        db.execute("INSERT INTO orders VALUES (4,'x',1)")


def test_run_sql_reports_errors_and_rows(db):
    assert "no such column" in db.run_sql("SELECT nope FROM orders")
    assert "rows (2)" in db.run_sql("SELECT id FROM orders WHERE city='Madison'")


def test_timeout_cancels_slow_query(tmp_path):
    p = tmp_path / "t.sqlite"; sqlite3.connect(p).close()
    d = ReadOnlyDB(p, time_limit=0.2)
    slow = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
    assert d.run_sql(slow).startswith("error")


def test_same_result_ignores_order_and_duplicates():
    assert same_result([(1,), (2,)], [(2,), (1,), (1,)])
    assert not same_result([(1,)], [(1,), (2,)])


def test_extract_sql():
    assert A.extract_sql("here:\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert A.extract_sql("SELECT 2") == "SELECT 2"


class FakeClient:
    """Replays scripted replies: the agent first runs a wrong query, sees the error, then submits a fix."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        msg = self.replies.pop(0)
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=10, completion_tokens=5))


def call(name, args, i):
    import json
    return NS(id=f"c{i}", function=NS(name=name, arguments=json.dumps(args)))


def test_agent_recovers_from_error(db):
    client = FakeClient([
        NS(content="", tool_calls=[call("run_sql", {"sql": "SELECT total FROM orders"}, 1)]),
        NS(content="", tool_calls=[call("run_sql", {"sql": "SELECT sum(amount) FROM orders"}, 2)]),
        NS(content="", tool_calls=[call("submit_sql", {"sql": "SELECT sum(amount) FROM orders"}, 3)]),
    ])
    ans = A.agent(client, "m", "total sales?", "", "schema", db)
    assert ans.sql == "SELECT sum(amount) FROM orders"
    assert ans.steps == 3 and ans.prompt_tokens == 30
    assert "no such column" in ans.trace[0]["result"]


def test_agent_falls_back_to_last_working_query(db):
    client = FakeClient([NS(content="", tool_calls=[call("run_sql", {"sql": "SELECT 1"}, i)]) for i in range(3)])
    ans = A.agent(client, "m", "q", "", "s", db, max_steps=3)
    assert ans.sql == "SELECT 1"


def test_prose_answer_gets_one_reminder_then_falls_back(db):
    client = FakeClient([
        NS(content="", tool_calls=[call("run_sql", {"sql": "SELECT 2"}, 1)]),
        NS(content="The answer is two.", tool_calls=None),
        NS(content="Still prose.", tool_calls=None),
    ])
    ans = A.agent(client, "m", "q", "", "s", db)
    assert ans.sql == "SELECT 2" and ans.steps == 3

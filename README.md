# SQL Question Agent

Ask a question in plain English about a real database and get back the SQL query that answers it. This project
compares two ways of doing that with the same open language model:

1. **One shot.** The model sees the database layout and the question and writes one query.
2. **Agent.** The model gets three tools (look at a table, run a read-only query, submit the final query). It can
   test its query, see errors or odd results, look at real values, and fix the query before it submits.

Each answer is scored by running it and comparing its rows with the rows of the official answer, so a query only
counts if it returns the right data.

## Data

The BIRD dev set: 1,534 real questions written by people over 11 real SQLite databases (a Czech bank's loans and
transactions, gas-station card payments, California schools, a Q&A forum, Formula 1 results and more), each with a
reference query. Downloaded at run time from `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip` (346 MB);
nothing is committed.

## How it works

| Part | File | What it does |
|---|---|---|
| Data | `sqlagent/data.py` | Downloads and unpacks BIRD dev, loads questions, prints each database's layout |
| Tools | `sqlagent/tools.py` | Opens the database **read-only** (SQLite `mode=ro`), cancels queries after 20 s, caps rows shown to the model at 30 |
| Agent | `sqlagent/agent.py` | One-shot prompt, and the tool-calling loop (at most 8 steps; one reminder if the model answers in prose; falls back to its last query that ran) |
| Scoring | `run_eval.py` | Runs both methods on the same questions in parallel; records accuracy by difficulty, latency, tokens, steps, and which questions the agent fixed or broke |

Any server that speaks the OpenAI chat API with tool calls works: Ollama on a laptop, or vLLM on a GPU.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 8 tests, no model needed
ollama pull qwen2.5:1.5b && python run_eval.py --smoke      # 10 questions on a laptop
bash efabric_run.sh                         # full run: vLLM + Qwen2.5-7B-Instruct, all 1,534 questions, one GPU
```

## Results

See `RESULTS.md`.

Built with AI pair-programming (Claude Code); I reviewed and ran it.

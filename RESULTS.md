# Results

Every number here is copied from `out/metrics.json` of the run described below.

## The run

| | |
|---|---|
| Command | `bash efabric_run.sh` |
| Date | 2026-12-22 (UTC) |
| Hardware | One NVIDIA RTX A5000 (24 GB), 24 CPU cores, 48 GB RAM (UW–Madison CS EFabric cluster) |
| Model | `Qwen/Qwen2.5-7B-Instruct`, served with vLLM |
| Questions | 1,533 of the 1,534 BIRD dev questions |

One question (id 701, database `codebase_community`) was left out because its official answer query did not finish
within the 120-second limit, so there was nothing to score against. An earlier attempt at this run crashed on that
query; the code now records such questions in `metrics.json` and skips them.

## Accuracy

A query counts as correct only when it runs and returns the same rows as the official answer.

| Method | All questions | Simple | Moderate | Challenging |
|---|---|---|---|---|
| One shot | 44.9% | 53.5% | 33.4% | 27.1% |
| Agent (can look at tables and test queries first) | 48.8% | 57.4% | 36.4% | 33.3% |

The agent is 3.9 points better overall, and the gain is largest on the challenging questions (27.1% to 33.3%).

## Where the gain comes from

| | One shot | Agent |
|---|---|---|
| Final queries that failed to run | 311 | 135 |
| Median time per question | 1.87 s | 8.32 s |
| Model calls per question | 1 | 3.01 |
| Tokens per question | 988 | 5,028 |
| Wall time for all 1,533 questions (32 at a time) | 106.7 s | 524.6 s |

- The clearest effect of the tools is on broken queries. One shot submitted 311 queries that failed when
  run (a wrong column or table name, a syntax error, or a query that ran past the 20-second limit). The agent,
  which can run its query before submitting, submitted 135.
- The agent answered 180 questions correctly that one shot got wrong, and got 121 wrong that one shot had right.
  So the net gain of about 60 questions hides a lot of movement in both directions: testing a query helps, but
  the extra steps also give the model chances to talk itself out of a correct answer.
- The price is about five times the tokens and four to five times the time per question.

## Caveats

- One model and one run. Requests are batched by the server, so repeat runs can differ by a few questions.
- BIRD's official answers are not perfect; some are wrong or ambiguous, which caps the score any method can reach.
- The agent may take at most 8 steps per question. A larger step budget was not tried.

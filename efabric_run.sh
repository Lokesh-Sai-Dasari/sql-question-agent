#!/usr/bin/env bash
# Full run on one GPU: serve an open model with vLLM, then score both methods on all 1,534 BIRD dev questions.
set -eo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
pip install -q "vllm>=0.6.4"
vllm serve "$MODEL" --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes > out/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models >/dev/null && break; sleep 10; done
python run_eval.py --limit 0 --workers 32 --base-url http://localhost:8000/v1 --model "$MODEL" --out out
kill %1 || true

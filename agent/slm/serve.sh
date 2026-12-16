#!/bin/bash
# serve.sh MODEL [GPU_FRACTION]: serve an open-weights model with vLLM on localhost:8000 and wait until it
# answers. vLLM gets its own environment, so its packages do not touch the ones the training uses.
set -e
MODEL=$1; FRAC=${2:-0.25}
pip install -q uv
[ -d /tmp/vllm-env ] || uv venv -q --python 3.12 /tmp/vllm-env
uv pip install -q --python /tmp/vllm-env/bin/python vllm
pgrep -f "vllm serve" > /dev/null || nohup /tmp/vllm-env/bin/vllm serve "$MODEL" --port 8000 --gpu-memory-utilization $FRAC --max-model-len ${CTX:-32768} \
  --enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER:-hermes} > vllm.log 2>&1 &
for i in $(seq 1 180); do
  curl -sf localhost:8000/v1/models > /dev/null && { echo "model is up after $((i * 10)) s"; exit 0; }
  sleep 10
done
tail -40 vllm.log; exit 1

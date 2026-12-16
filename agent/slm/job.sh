#!/bin/bash
# job.sh MODEL HOURS "TASK": the whole agent run on the node. Serve the model, then hand it the brief.
# The job code is the content of nqs/ plus agent/ (AGENT.md, skills/, slm/) and open_targets.json.
set -e
MODEL=$1; HOURS=$2; TASK=$3
bash serve.sh "$MODEL" ${GPU_FRACTION:-0.25}
python -u loop.py --model "$MODEL" --hours "$HOURS" --task "$TASK"

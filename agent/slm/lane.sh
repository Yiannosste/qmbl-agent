#!/bin/bash
# lane.sh MODEL HOURS TASK_FILE [WORK_FOLDER]: run the agent as one lane of a job that already has the training code
# and the verifier in its work folder. The agent gets its own folder with a copy of the code, so it cannot
# touch the files of other lanes. Safe to repeat after an eviction: the loop reloads its notes from blob.
set -e
W=$PWD; F=$W/slm_files; D=$W/${4:-slm_work}
mkdir -p $D && cd $D
for f in $W/*.py $W/*.sh $W/instances; do
  [ -e $(basename $f) ] || cp -r $f .
done
[ -e verifier ] || ln -s $W/verifier verifier
# Each agent keeps its runs under its own blob prefix, so two agents never resume each other's checkpoints.
grep -q "runs/${4:-slm_work}_" run_task.sh || sed -i "s|BLOB_PREFIX=runs/\$N|BLOB_PREFIX=runs/${4:-slm_work}_\$N|" run_task.sh
cp -r $F/AGENT.md $F/NODE.md $F/skills $F/loop.py $F/serve.sh $F/open_targets.json .
# EXTRA_SKILLS=1 adds the skills written for small models (skills_extra/) to the seven original ones.
[ -z "$EXTRA_SKILLS" ] || cp -r $F/skills_extra/* skills/
# With LLM_URL set the model is a hosted endpoint. Without it the model is served here with vLLM.
if [ -z "$LLM_URL" ]; then
  bash serve.sh "$1" ${GPU_FRACTION:-0.25}; LLM_URL=http://localhost:8000/v1
fi
python -u loop.py --model "$1" --url "$LLM_URL" --hours "$2" --task "$(cat $F/$3)"

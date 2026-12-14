#!/bin/bash
# lane.sh MODEL HOURS TASK_FILE: run the agent as one lane of a job that already has the training code
# and the verifier in its work folder. The agent gets its own folder with a copy of the code, so it cannot
# touch the files of other lanes. Safe to repeat after an eviction: the loop reloads its notes from blob.
set -e
W=$PWD; F=$W/slm_files; D=$W/slm_work
mkdir -p $D && cd $D
for f in train.py states.py blob.py blob_push.py run_task.sh vscore.sh lpcheck.sh instances; do
  [ -e $f ] || cp -r $W/$f .
done
[ -e verifier ] || ln -s $W/verifier verifier
cp -r $F/AGENT.md $F/NODE.md $F/skills $F/loop.py $F/serve.sh $F/open_targets.json .
bash serve.sh "$1" ${GPU_FRACTION:-0.25}
python -u loop.py --model "$1" --hours "$2" --task "$(cat $F/$3)"

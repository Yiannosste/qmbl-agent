#!/bin/bash
# waitfor.sh JOB BLOB_PREFIX [MAX_MINUTES] [RUN ...]
# Wait until a blob with this prefix exists, the job ends, or the time is up. Then print the status.
# The agent runs it in the background, so it wakes up on a result and does not poll by hand.
cd "$(dirname "$0")"
J=$1; B=$2; M=${3:-30}; shift 3
for i in $(seq 1 $(( M * 2 ))); do
  r=$(python -c "
import azjob
n = azjob.ls('$B')
s = azjob.status('$J')[0]
alive = ('Running', 'Queued', 'Starting', 'Preparing', 'NotStarted', 'Provisioning')
print('FOUND' if n else ('wait' if s in alive else 'JOBEND ' + str(s)))" 2>/dev/null)
  case "$r" in FOUND*|JOBEND*) break;; esac
  sleep 30
done
echo "result: $r"; date -u; python st.py $J "$@" 2>&1 | tail -9
python -c "
import azjob; print(azjob.log('$J', 400))" | grep -E "agentd|Error|Traceback|score\] E/site|not scored|killed" | tail -12 | cut -c1-200

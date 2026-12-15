#!/bin/bash
# run_task.sh NAME INSTANCE_FILE STATE [train.py options]
# One record attempt: train (resumable), then two verifier measurements at the full budget and the logpsi-check.
# Several of these run side by side on one GPU. Each one syncs to its own blob prefix runs/NAME.
# SCORE_BELOW=x: score only if the state's own energy per site is below x. Set x a little below the bar,
# so a run that missed it costs no verifier time.
set -eo pipefail
N=$1; I=$2; S=$3; shift 3
export BLOB_PREFIX=runs/$N
R=out_$N; mkdir -p $R
# INIT_FROM=OTHER: start from the saved parameters of the finished run OTHER. A restart of this run still
# resumes from its own checkpoint.
if [ -n "$INIT_FROM" ]; then
  mkdir -p init_$INIT_FROM
  BLOB_PREFIX=runs/$INIT_FROM python -c "import blob; blob.pull('init_$INIT_FROM')"
  [ -f init_$INIT_FROM/measure.json ] || { echo "run $INIT_FROM has not finished"; exit 4; }
  set -- "$@" --init init_$INIT_FROM/params.msgpack
fi
python train.py --verifier verifier --state $S --instance-file $I --out $R "$@" 2>&1 | tee -a $R/train.log
python blob_push.py $R
if [ -n "$SCORE_BELOW" ]; then
  python -c "import json,sys; e=json.load(open('$R/measure.json'))['energy_per_site']; print('energy',e,'score below',$SCORE_BELOW); sys.exit(0 if e < $SCORE_BELOW else 3)" || { echo "not scored: above $SCORE_BELOW"; exit 0; }
fi
bash vscore.sh $N $I $S 1
bash vscore.sh $N $I $S 2
bash lpcheck.sh $N $I $S

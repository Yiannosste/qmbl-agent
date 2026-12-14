#!/bin/bash
# vscore.sh NAME INSTANCE_FILE STATE SEED [extra op_verify score options]
# One verifier measurement of the state saved under runs/NAME, at the frozen budget of 65,536 samples.
# The result is kept as score_full_SEED.json. Safe to repeat: a seed that is already scored is skipped.
# Do not lower the budget to save time. With fewer samples per chain the R-hat gate fails by construction.
set -eo pipefail
N=$1; I=$(realpath $2); S=$(realpath ${3%%:*}):${3##*:}; SEED=$4; shift 4
export BLOB_PREFIX=runs/$N
R=$(realpath -m out_$N); mkdir -p $R
python -c "import blob; blob.pull('$R')"
[ -f $R/score_full_$SEED.json ] && { echo "seed $SEED already scored"; exit 0; }
cd verifier
python -u op_verify.py score --instance-file $I --state $S --params $R/params.msgpack --seed $SEED --chunk-size ${SCORE_CHUNK:-65536} --out $R/score_full_$SEED.json "$@" 2>&1 | grep --line-buffered -v "burn-in" | sed -u "s/^/[$N s$SEED] /" | tee $R/score_full_$SEED.log
cd .. && python -c "import blob; blob.push('$R', names=['score_full_$SEED.json','score_full_$SEED.log'])"

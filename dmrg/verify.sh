#!/bin/bash
# verify.sh STATE.h5 INSTANCE.json [threads]: score an MPS file with the leaderboard's verifier.
# Writes STATE.score.json (the scorecard) and STATE.verify.txt (the verifier's log lines) next to the state.
# The variance step is off: at these bond dimensions it does not fit in 15 GB of memory.
state=$(realpath $1); inst=$(realpath $2); th=${3:-1}
cd ${VERIFIER:-verifier}
OMP_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th python3 op_verify.py mps-score --instance-file $inst --mps $state \
  --seed 1 --variance no --out ${state%.h5}.score.json 2>&1 | grep "^\[mps" | grep -v "contraction layers" > ${state%.h5}.verify.txt
tail -1 ${state%.h5}.verify.txt

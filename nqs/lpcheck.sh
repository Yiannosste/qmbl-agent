#!/bin/bash
# lpcheck.sh NAME INSTANCE_FILE STATE: the verifier's logpsi-check of the state saved under runs/NAME.
# It reloads the state from the checkpoint and compares log psi on the saved configurations.
set -eo pipefail
N=$1; I=$(realpath $2); S=$(realpath ${3%%:*}):${3##*:}
export BLOB_PREFIX=runs/$N
R=$(realpath -m out_$N); mkdir -p $R
python -c "import blob; blob.pull('$R')"
cd verifier
python op_verify.py logpsi-check --instance-file $I --state $S --params $R/params.msgpack --configs $R/configs.npz 2>&1 | tee $R/logpsi_check.txt | tail -8
cd .. && python -c "import blob; blob.push('$R', names=['logpsi_check.txt'])"

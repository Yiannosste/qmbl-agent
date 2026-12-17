# run_one.sh NAME INSTANCE INIT ITERS CHAINS CHUNK : train, measure, two verifier scores.
# Resumable: pulls what earlier attempts pushed to blob runs/p0/NAME*, and skips the steps that are done.
set -u
N=$1; I=inst/HEG2D__$2.json; INIT=$3; IT=$4; CH=$5; CK=$6
for d in $N ${N}_s1 ${N}_s2; do mkdir -p out_$d; BLOB_PREFIX=runs/p0/$d python -c "import blob; blob.pull('out_$d')"; done
if [ ! -f out_$N/measure.json ]; then
  if [ -f out_$N/params.pkl ]; then INIT=out_$N/start.pkl; cp out_$N/params.pkl $INIT; IT=$(( IT / 3 )); fi
  bash lane.sh $N python heg/train.py --verifier verifier --lr 0.05 --trust 0.3 --iters $IT --measure 150 --instance-file $I --out out_$N --chains $CH --chunk $CK --init $INIT
fi
python -c "import sys,pickle; sys.path.insert(0,'verifier/adapters'); from jax_npz import save_tree; save_tree('out_$N/p.npz', pickle.load(open('out_$N/params.pkl','rb')))"
S="env QMBL_CHILD_SANDBOX=0 python verifier/op_verify.py score --instance-file $I --state jax:heg/nbf.py:build --params out_$N/p.npz --chunk-size 16"
[ -f out_${N}_s1/score_1.json ] || bash lane.sh ${N}_s1 $S --seed 1 --out out_${N}_s1/score_1.json
[ -f out_${N}_s2/score_2.json ] || bash lane.sh ${N}_s2 $S --seed 2 --second --out out_${N}_s2/score_2.json

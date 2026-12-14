---
name: run-on-node
description: The exact commands for one record attempt on the node, with a worked example. Read before the first run.
---
# Run on the node

One command does the whole attempt: it trains, measures the state twice with the verifier, combines the two
measurements and runs the logpsi-check.

```
bash run_task.sh NAME INSTANCE_FILE STATE [train.py options]
```

- `NAME`: your name for the run. Begin it with `slm_`. The files go to `out_NAME/`.
- `INSTANCE_FILE`: a file in `instances/`.
- `STATE`: `states.py:FUNCTION`. List the functions with `grep -n "^def " states.py`. Pick the one for the
  lattice. The `neural-state` skill says which prefactor fits which phase.
- Options go to `train.py`. See them with `python train.py -h`.

## Worked example

The J1-J2 model on the periodic 6x6 square lattice, Neel side, 4 layers:

```
bash run_task.sh slm_j36 instances/J1J2__square_36_P_0.35.json states.py:sq_l4f8 --iters 300 --samples 2048 --chains 1024 --lr 0.02 --chunk 4096
```

Start it with the `start` tool, not with `sh`. It runs for 20 to 60 minutes.

## Read the result

- While it trains: `tail` shows lines with the step and the energy per site `E`. It should fall and flatten.
- When it ends, look at `out_NAME/`:
  - `measure.json`: the state's own energy per site.
  - `score_1.json`, `score_2.json`: the two verifier measurements.
  - `entry.json`: the verifier's verdict. Read `energy_per_site`, `sigma_per_site`, `verified`, `new_record`.
  - `logpsi_check.txt`: must end without an error.
- Print the verdict with:
  `python -c "import json; e=json.load(open('out_NAME/entry.json')); print({k: e.get(k) for k in ('energy_per_site','sigma_per_site','verified','new_record')})"`

A run is a record only if `verified` and `new_record` are both true.

## If it fails

Read the last lines with `tail`. An argument error means the command does not match the pattern above. Do not
start the same command twice. Change it first.

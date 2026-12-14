---
name: train-vmc
description: Train a neural state with stochastic reconfiguration and decide when to stop. Use for every GPU run.
---
# Train with VMC

`nqs/train.py` runs NetKet's `VMC_SR` (stochastic reconfiguration in sample space) on the verifier's own
Hamiltonian. `nqs/run_task.sh` trains, then scores.

## Settings that worked

- 1024 Metropolis chains with exchange moves, 2048 to 4096 samples per step, dense Jacobian.
- Learning rate 0.02 with cosine decay to 5%. Diagonal shift from 1e-2 to 1e-4, exponential.
- 300 steps are enough at 36 to 144 sites when the prefactor is right. The triangular lattice needed 600.
- 4 layers of 8 features first. Go to 6 layers only if 4 stall above the bar.

## Read the curve

- **Energy follows the learning rate.** On the triangular lattice the energy sat on a noise floor set by the
  step size. Raising the rate on a resumed run lost 0.004 per site. More samples and a lower rate late in the
  run won it back, and that was the margin of the record.
- **Not finite.** If the energy is NaN or jumps up by orders of magnitude, `train.py` exits and keeps the
  last checkpoint. Retry once with half the rate and a larger shift. If it diverges again, drop the target.
- **Plateau above the bar.** Compare with the bar minus 2 sigma, not with the bar. If the curve is flat
  there, stop the lane.

## Practical

- Runs resume from `params.msgpack` and `history.json`. The cosine schedule is a function of the absolute
  step, so changing `--iters` or `--lr` on resume stretches it. Do that on purpose or not at all.
- `--deadline` stops training at a wall-clock time and still measures the state. Use it when the job has a
  time limit and the scoring must fit in.
- `SCORE_BELOW` skips the verifier when the trained state missed the bar.
- Three or four runs share one A100 80 GB. A 4096-sample step at 144 sites takes about 36 GB, so count memory
  before adding a lane.

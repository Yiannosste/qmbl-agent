# GCNN with sign-rule prefactor (QMBL agent) on J1J2/square_144_P_0.52

A group-convolutional state for the spin-1/2 J1-J2 Heisenberg model on the periodic 12 x 12 square lattice at
J2 = 0.52: log psi(x) = GCNN(x) + i pi N_up(A), where A is the sublattice of even x + y. The second term is the
Marshall sign of the unfrustrated model and the network learns the deviation from it. The network is NetKet's
`GCNN` over the full space group (translations and C4v, 1152 elements) in the trivial representation: 6 layers of
8 feature maps, complex parameters, complex output, 369,840 parameters. The same family with 4 layers, trained
for 400 steps, stopped at -0.49078 at J2 = 0.52, above the bar, so the depth is what made the difference.

It was trained with my own stochastic reconfiguration step (`nqs/lowmem_sr.py`, the sample-space form with one real copy of the
Jacobian, half the memory of NetKet's dense mode; it gives the same update as NetKet's `VMC_SR` to 1e-14,
`nqs/check_lowmem_sr.py`) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 2048 samples per step from 1024 Metropolis chains with exchange moves on the J1 and J2 bonds, 350 steps from NetKet's default initialisation, learning rate 0.02 with cosine decay to 5 %, diagonal shift from 1e-2 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/J1J2__square_144_P_0.52/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.491453 +- 2.4e-05 (seed 1) and -0.491468 +- 2.4e-05 (seed 2). `op_verify.py combine` of the two gave
-0.491461 +- 1.7e-05, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0129); `tails` (warn: Hill tail index 2.80 (sqrt-n 2.80, 0.1% 3.39)); `modes` (warn: high-log|psi| chains 0.008 at +1.37, weight 0.122). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0138); `tails` (warn: Hill tail index 2.60 (sqrt-n 2.60, 0.1% 3.05)); `modes` (warn: high-log|psi| chains 0.016 at +1.08, weight 0.135).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.491441 +- 2.4e-05: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0078). The two energies differ by 0.7 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.49120333(3.3e-5) (VMC, GCNN, patunz, QMBL Open Problems entry 2026-12-03) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

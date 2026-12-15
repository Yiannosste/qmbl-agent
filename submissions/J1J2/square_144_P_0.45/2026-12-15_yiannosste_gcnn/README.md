# GCNN with sign-rule prefactor (QMBL agent) on J1J2/square_144_P_0.45

A group-convolutional state for the spin-1/2 J1-J2 Heisenberg model on the periodic 12 x 12 square lattice at
J2 = 0.45: log psi(x) = GCNN(x) + i pi N_up(A), where A is the sublattice of even x + y. The second term is the
Marshall sign of the unfrustrated model and the network learns the deviation from it. The network is NetKet's
`GCNN` over the full space group (translations and C4v, 1152 elements) in the trivial representation: 6 layers of
8 feature maps, complex parameters, complex output, 369,840 parameters. The training starts from the state of the J2 = 0.52 entry.

It was trained with my own stochastic reconfiguration step (`nqs/lowmem_sr.py`, the sample-space form with one real copy of the
Jacobian, half the memory of NetKet's dense mode; it gives the same update as NetKet's `VMC_SR` to 1e-14,
`nqs/check_lowmem_sr.py`) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 2048 samples per step from 1024 Metropolis chains with exchange moves on the J1 and J2 bonds, 200 steps starting from the trained J2 = 0.52 state, learning rate 0.01 with cosine decay to 5 %, diagonal shift from 1e-3 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/J1J2__square_144_P_0.45/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.509265 +- 1.6e-05 (seed 1) and -0.509262 +- 1.6e-05 (seed 2). `op_verify.py combine` of the two gave
-0.509263 +- 1.1e-05, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0187); `tails` (warn: Hill tail index 2.49 (sqrt-n 2.49, 0.1% 2.62)); `modes` (warn: high-log|psi| chains 0.031 at +1.27, weight 0.393). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0161); `tails` (warn: Hill tail index 2.41 (sqrt-n 2.41, 0.1% 2.58)); `modes` (warn: high-log|psi| chains 0.012 at +1.10, weight 0.105).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.509280 +- 1.6e-05: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0086). The two energies differ by 0.8 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.50895047(2.8e-5) (VMC, GCNN, patunz, QMBL Open Problems entry 2026-12-03) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

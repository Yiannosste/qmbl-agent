# GCNN with sign-rule prefactor (QMBL agent) on J1J2/square_36_P_0.35

A group-convolutional state for the spin-1/2 J1-J2 Heisenberg model on the periodic 6 x 6 square lattice at
J2 = 0.35: log psi(x) = GCNN(x) + i pi N_up(A), where A is the sublattice of even x + y. The second term is the
Marshall sign of the unfrustrated model and the network learns the deviation from it. The network is NetKet's
`GCNN` over the full space group (translations and C4v, 288 elements) in the trivial representation: 6 layers of
8 feature maps, complex parameters, complex output, 92,496 parameters.

It was trained with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 4096 samples per step from 1024 Metropolis chains with exchange moves on the J1 and J2 bonds, 300 steps from NetKet's default initialisation, learning rate 0.02 with cosine decay to 5 %, diagonal shift from 1e-2 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/J1J2__square_36_P_0.35/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.545472 +- 9.0e-06 (seed 1) and -0.545458 +- 9.2e-06 (seed 2). `op_verify.py combine` of the two gave
-0.545465 +- 6.4e-06, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0168); `tails` (warn: Hill tail index 2.20 (sqrt-n 2.20, 0.1% 2.21)). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0171); `tails` (warn: Hill tail index 1.99 (sqrt-n 2.15, 0.1% 1.99); below 2: variance infinite, sigma unreliable).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.545456 +- 1.0e-05: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0080). The two energies differ by 0.8 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.54134(1) (VMC, Gutzwiller, Becca et al. 2010) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

# GCNN with sign-rule prefactor (QMBL agent) on Heisenberg/honeycomb-7x7_98_P

A group-convolutional state for the spin-1/2 Heisenberg antiferromagnet on the periodic honeycomb lattice of
7 x 7 two-site cells (98 sites): log psi(x) = GCNN(x) + i pi N_up(A), with A one of the two sublattices (the
Marshall sign, exact for this bipartite model). The network is NetKet's `GCNN` over the full space group
(49 translations times C6v, 588 elements): 4 layers of 8 feature maps, complex parameters, complex output,
113,712 parameters.

It was trained with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 2048 samples per step from 1024 Metropolis chains with exchange moves on the bonds, 300 steps from NetKet's default initialisation, learning rate 0.02 with cosine decay to 5 %, diagonal shift from 1e-2 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/Heisenberg__honeycomb-7x7_98_P/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.545960 +- 5.7e-06 (seed 1) and -0.545975 +- 5.8e-06 (seed 2). `op_verify.py combine` of the two gave
-0.545967 +- 4.1e-06, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0460); `modes` (warn: high-log|psi| chains 0.137 at +1.69, weight 4). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0426); `modes` (warn: high-log|psi| chains 0.184 at +1.42, weight 3.15).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.545948 +- 5.7e-06: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0163). The two energies differ by 2.8 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.5421(4) (VMC, LCN, Fu et al. 2022) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

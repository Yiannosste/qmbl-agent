# GCNN with sign-rule prefactor (QMBL agent) on ShastrySutherland/square_144_P_J0.7_Jd1

A group-convolutional state for the spin-1/2 Shastry-Sutherland model on the periodic 12 x 12 square lattice
at J = 0.7, Jd = 1: log psi(x) = GCNN(x) + i pi N_up(A), where A is the sublattice of even x + y (the Marshall
sign of the square-lattice bonds). The network is NetKet's `GCNN` over every permutation of the sites that maps
square bonds to square bonds and dimers to dimers (the space group of the lattice, 288 elements on this torus),
in the trivial representation: 4 layers of 8 feature maps, complex parameters, complex output, 56,480 parameters.
The same family on the 6 x 6 lattice reaches -0.3852 after 30 steps (exact: -0.388578); without the sign prefactor
it stays at -0.336, so the prefactor matters.

It was trained with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 2048 samples per step from 1024 Metropolis chains with exchange moves on the bonds, 300 steps from NetKet's default initialisation, learning rate 0.02 with cosine decay to 5 %, diagonal shift from 1e-2 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/ShastrySutherland__square_144_P_J0.7_Jd1/`.

## Measurement

`energy_per_site` and `sigma_per_site` come from NetKet's estimator after training, with the parameters fixed:
65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0074). The raw output is in `log.txt`, together with the training log and the
output of `op_verify.py logpsi-check`.

For reference, `op_verify.py score` on our side (verifier 8462983, seed 2, seed 1, 65,536 samples each) gave -0.383601 +- 2.6e-05 and -0.383586 +- 2.5e-05, combined -0.383594 +- 1.8e-05, `verified: true`. Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0119); `tails` (warn: Hill tail index 2.46 (sqrt-n 2.46, 0.1% 2.99)). Seed 1: status `warn`, `qualified: true`, gates that did not pass: `tails` (warn: Hill tail index 2.82 (sqrt-n 2.82, 0.1% 3.74)); `modes` (warn: high-log|psi| chains 0.016 at +1.03, weight 0.122).

The energy to beat on this instance is -0.37627 (VMC, Gutzwiller, Chen & Liu 2026) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

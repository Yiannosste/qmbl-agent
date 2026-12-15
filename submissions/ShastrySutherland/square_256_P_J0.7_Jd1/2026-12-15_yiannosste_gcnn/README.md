# GCNN with sign-rule prefactor (QMBL agent) on ShastrySutherland/square_256_P_J0.7_Jd1

A group-convolutional state for the spin-1/2 Shastry-Sutherland model on the periodic 16 x 16 square lattice
at J = 0.7, Jd = 1: log psi(x) = GCNN(x) + i pi N_up(A), where A is the sublattice of even x + y (the Marshall
sign of the square-lattice bonds). The network is NetKet's `GCNN` over every permutation of the sites that maps
square bonds to square bonds and dimers to dimers (the space group of the lattice, 512 elements on this torus),
in the trivial representation: 4 layers of 8 feature maps, complex parameters, complex output, 100,384 parameters.
It is the same state as the 12 x 12 entry, on a larger lattice.

It was trained with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 2048 samples per step from 1024 Metropolis chains with exchange moves on the bonds, 300 steps from NetKet's default initialisation, learning rate 0.02 with cosine decay to 5 %, diagonal shift from 1e-2 to 1e-4.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/ShastrySutherland__square_256_P_J0.7_Jd1/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.380419 +- 3.0e-05 (seed 1) and -0.380487 +- 3.0e-05 (seed 2). `op_verify.py combine` of the two gave
-0.380453 +- 2.1e-05, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0123); `tails` (warn: Hill tail index 2.93 (sqrt-n 2.93, 0.1% 3.07)); `modes` (warn: high-log|psi| chains 0.039 at +1.15, weight 0.393). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0112); `modes` (warn: high-log|psi| chains 0.035 at +1.29, weight 0.462).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.380458 +- 3.1e-05: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0083). The two energies differ by 0.1 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.37642 (VMC, Gutzwiller, Chen & Liu 2026) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

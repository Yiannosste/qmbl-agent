# GCNN with 120-degree phase prefactor (QMBL agent) on Heisenberg/triangular_144_P

A group-convolutional state for the spin-1/2 Heisenberg antiferromagnet on the periodic 12 x 12 triangular
lattice: log psi(x) = GCNN(x) + i (2 pi / 3) sum_{i up} c_i, where c_i = 0, 1, 2 is the three-sublattice colour of
site i. The second term holds the phases of the classical 120-degree state with the ordering plane perpendicular
to the quantisation axis, and the network learns the deviation from it. The network is NetKet's `GCNN` over the
translations and the C3 rotations about a site (432 elements), which keep the colours: 4 layers of 8 feature
maps, complex parameters, complex output, 84,128 parameters.

It was trained with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at 8462983): 600 steps from NetKet's default initialisation, 1024 Metropolis chains with exchange moves on the bonds: 225 steps with 2048 samples per step and the learning rate going from 0.02 to 0.009, then 375 steps with 4096 samples per step and the learning rate going from 0.009 to 0.0007 (cosine). Diagonal shift from 1e-2 to 1e-4. The energy followed the learning rate closely (a noise floor), so the second part with more samples and a smaller rate gave the last 0.004 per site.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), with the training history and our verifier scores
under `results/Heisenberg__triangular_144_P/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at 8462983, 65,536 samples per seed,
gave -0.549774 +- 2.7e-05 (seed 1) and -0.549816 +- 2.5e-05 (seed 2). `op_verify.py combine` of the two gave
-0.549797 +- 1.8e-05, `verified: true`, `new_record: true`. `samples` counts both runs. The verifier's error bar is the
largest of its three estimates (chain means, blocking, autocorrelation time).

Seed 1: status `pass`, `qualified: true`, all gates pass. Seed 2: status `warn`, `qualified: true`, gates that did not pass: `modes` (warn: high-log|psi| chains 0.008 at +1.06, weight 0.0656).

For comparison, NetKet's estimator after training, with the parameters fixed, gave -0.549830 +- 3.4e-05: 65536 samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain
statistics (split R-hat 1.0082). The two energies differ by 0.9 sigma, with both errors added in quadrature.

The raw output of every run is in `log.txt`, together with the training log and the output of
`op_verify.py logpsi-check`.

The energy to beat on this instance is -0.54933(10) (VMC, 2D RNN, Moss et al. 2025) per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

# Neural Slater-Jastrow-backflow (QMBL agent) on HEG2D/square_69_P_69_0_20

A neural Slater-Jastrow-backflow state for the 2D electron gas, 69 electrons in the square cell of the
instance, Gamma twist. The electrons first move to backflow positions y_i = r_i + sum_j eta(f_ij) s_ij,
where s_ij is the periodic displacement and eta a small network of the pair features (periodic distance,
cos of the displacement, same spin or not). The Slater determinants of closed-shell plane waves are taken at
the y_i. The Jastrow factor has the exact cusp (1 for opposite spins, 1/3 for equal spins in 2D) times
r / (1 + r / F), plus (r / L)^2 times a second small network of the same features. 741 parameters, the same
count for every N, so a state trained at one N or rs is a starting point for another.

It was trained by variational Monte Carlo with stochastic reconfiguration on the verifier's own local energy
(Ewald sum and kinetic energy from `qrec_verify/continuum.py` at 922cbd9): a warm start from our 57-electron state at rs = 20, then 600 steps. Each step uses all-electron
Gaussian Metropolis moves and a trust region on the update.
Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0), state in `heg/nbf.py`, training in `heg/train.py`,
with the last training log and our verifier scores under `results/HEG2D__square_69_P_69_0_20/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's, per electron. `op_verify.py score` at 922cbd9, 65,536 samples
per seed, gave -0.04623920 +- 1.1e-06 (seed 1) and -0.04624079 +- 1.1e-06 (seed 2). `op_verify.py combine` of the two gave -0.04623998 +- 7.6e-07, `verified: true`,
`new_record: true`. `samples` counts both runs. The verifier ran the state in a plain child process
(`QMBL_CHILD_SANDBOX=0`), since the cloud container does not allow user namespaces.

Seed 1: status `warn`, `qualified: true`, gates that did not pass: `modes` (warn: high-log|psi| chains 0.008 at +1.01, weight 0.0593). Seed 2: status `warn`, `qualified: true`, gates that did not pass: `rhat` (warn: max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0104); `modes` (warn: high-log|psi| chains 0.008 at +1.21, weight 0.0877).

For comparison, the training code measured -0.04623780 +- 8.8e-07 per electron after training (150 blocks of
the mean local energy over all walkers, blocking error). The two differ by 1.9 sigma.

The raw output is in `log.txt`, together with the output of `op_verify.py logpsi-check`.

The energy to beat on this instance is -0.04608500 (VMC, Tanatar and Ceperley 1989) per electron.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.

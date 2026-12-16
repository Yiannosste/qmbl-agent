# GCNN with sign-rule prefactor (QMBL agent driven by Mistral Small 3.1) on Heisenberg/honeycomb-7x7_98_P

This entry tests one question: can a small open model drive the same agent as our main entry and reach a
verified energy below the bar? The state, the training code and the verifier are the same as in our main
entries; only the model that makes the decisions changes. Here it is Mistral Small 3.1 (mistral-small-2503), called through a plain
tool loop (`agent/slm/loop.py`) with the agent brief `agent/AGENT.md` and 8 skills.

A group-convolutional state on the periodic honeycomb 7 x 7 lattice (98 sites) times the Marshall sign,
4 layers of 8 feature maps, 113,712 parameters (`hc_l4f8`).

It was trained with NetKet's `VMC_SR` on the verifier's own Hamiltonian (8462983), 300 steps from NetKet's
default initialisation. Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The training history, all
verifier scorecards and the agent's notes, report and full transcript are under `results/Heisenberg__honeycomb-7x7_98_P__mistral-hc7/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's: `op_verify.py combine` at 8462983 of seeds
1 and 3, 65,536 samples each, agreement 1.33 sigma, `verified: true`,
`new_record: true`. Seed 1: -0.545800 +- 1.1e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0290); `modes` warn (high-log|psi| chains 0.082 at +1.23, weight 0.956). Seed 2: -0.545792 +- 1.0e-05, status `fail`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0286); `thermalisation` fail (Geweke z -1.70, halves z -1.06, MSER cut 13.7% (z -3.03)); `modes` warn (high-log|psi| chains 0.055 at +1.49, weight 1.09). Seed 3: -0.545779 +- 1.1e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0307); `modes` warn (high-log|psi| chains 0.047 at +1.79, weight 1.67).
NetKet's own estimate after training was -0.545807 +- 1.1e-05. The raw output is in `log.txt`.

The energy to beat on this instance is -0.5421(4) (VMC, LCN, Fu et al. 2022) per site.

## AI involvement

What the model did: This instance is not in the worked example. The model picked `states.py:hc_l4f8` from the code, fixed two
chunk-size errors of its own, and trained from NetKet's default initialisation (energy -0.380 at
step 0). `run_task.sh` measured seed 1. The model then spent steps on things that did not help (it
tried to install Node.js) and stopped before the second measurement.

What I did: I wrote the loop and the skills, chose the instance and the time budget. I ran the second measurement (seed 2) and the combine through the job queue. Seed 2 failed the
thermalisation gate (MSER cut 13.7 %, z -3.03), so `combine` of seeds 1 and 2 said `verified: false`.
I then ran a third measurement (seed 3). `energy_per_site` is the combine of seeds 1 and 3. All three
scorecards are in `results/`.

The target was picked by me, knowing our main agent had already beaten the bar on it.

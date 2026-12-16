# GCNN with sign-rule prefactor (QMBL agent driven by Mistral Small 3.1) on J1J2/square_36_P_0.35

This entry tests one question: can a small open model drive the same agent as our main entry and reach a
verified energy below the bar? The state, the training code and the verifier are the same as in our main
entries; only the model that makes the decisions changes. Here it is Mistral Small 3.1 (mistral-small-2503), called through a plain
tool loop (`agent/slm/loop.py`) with the agent brief `agent/AGENT.md` and 8 skills.

NetKet's `GCNN` over the full space group of the periodic 6 x 6 lattice (translations and C4v) times the
Marshall sign, 4 layers of 8 feature maps, 55,616 parameters (`sq_l4f8`).

It was trained with NetKet's `VMC_SR` on the verifier's own Hamiltonian (8462983), 300 steps from NetKet's
default initialisation. Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The training history, all
verifier scorecards and the agent's notes, report and full transcript are under `results/J1J2__square_36_P_0.35__mistral-j36/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's: `op_verify.py combine` at 8462983 of seeds
1 and 2, 65,536 samples each, agreement 0.29 sigma, `verified: true`,
`new_record: true`. Seed 1: -0.545374 +- 1.4e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0127); `thermalisation` warn (Geweke z +0.13, halves z -0.52, MSER cut 19.6% (z +0.39)); `tails` warn (Hill tail index 1.45 (sqrt-n 1.81, 0.1% 1.45); below 2: variance infinite, sigma unreliable). Seed 2: -0.545380 +- 1.4e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0186); `tails` warn (Hill tail index 1.38 (sqrt-n 1.91, 0.1% 1.38); below 2: variance infinite, sigma unreliable); `modes` warn (high-log|psi| chains 0.008 at +1.08, weight 0.0682).
NetKet's own estimate after training was -0.545393 +- 1.4e-05. The raw output is in `log.txt`.

The energy to beat on this instance is -0.54134(1) (VMC, Gutzwiller, Becca et al. 2010) per site.

## AI involvement

What the model did: It read the skills, picked `states.py:sq_l4f8`, and ran `run_task.sh` (training, two verifier measurements,
combine, logpsi-check). Its first call had a chunk size larger than the samples per step; it read the
error and fixed it. It then ran two more verifier measurements of its own with `vscore.sh`.

What I did: I wrote the loop and the skills, chose the instance and the time budget. Nothing beyond the loop itself. Every command on the node was the model's.

The 8th skill (`agent/slm/skills_extra/run-on-node`) holds a worked example on this very instance, with the
state name and the training options. So this entry shows that the model can follow a recipe end to end,
not that it found one.

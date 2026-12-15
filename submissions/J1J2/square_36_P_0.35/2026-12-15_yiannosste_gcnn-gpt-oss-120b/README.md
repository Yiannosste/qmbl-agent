# GCNN with sign-rule prefactor (QMBL agent driven by gpt-oss-120b) on J1J2/square_36_P_0.35

This entry tests one question: can a small open model drive the same agent as our main entry and reach a
verified energy below the bar? The state, the training code and the verifier are the same as in our main
entries; only the model that makes the decisions changes. Here it is gpt-oss-120b, called through a plain
tool loop (`agent/slm/loop.py`) with the agent brief `agent/AGENT.md` and 7 skills.

NetKet's `GCNN` on the periodic 6 x 6 lattice times a fixed sign prefactor, 6 layers of 8 feature maps,
46,416 parameters (`sq_stripe_l6f8`). The model picked the stripe sign rule, which fits large J2; at
J2 = 0.35 the Marshall rule is the natural one. The network learned past it anyway.

It was trained with NetKet's `VMC_SR` on the verifier's own Hamiltonian (8462983), 800 steps from NetKet's
default initialisation. Code and checkpoint: https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The training history, all
verifier scorecards and the agent's notes, report and full transcript are under `results/J1J2__square_36_P_0.35__oss-j36/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's: `op_verify.py combine` at 8462983 of seeds
1 and 2, 65,536 samples each, agreement 0.90 sigma, `verified: true`,
`new_record: true`. Seed 1: -0.545402 +- 1.6e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0158); `tails` warn (Hill tail index 1.70 (sqrt-n 1.88, 0.1% 1.70); below 2: variance infinite, sigma unreliable). Seed 2: -0.545421 +- 1.4e-05, status `warn`, `rhat` warn (max split R-hat (bulk/folded, e_loc and log|psi|) = 1.0162); `tails` warn (Hill tail index 2.07 (sqrt-n 2.16, 0.1% 2.07)); `modes` warn (high-log|psi| chains 0.008 at +1.03, weight 0.0618).
NetKet's own estimate after training was -0.545415 +- 1.5e-05. The raw output is in `log.txt`.

The energy to beat on this instance is -0.54134(1) (VMC, Gutzwiller, Becca et al. 2010) per site.

## AI involvement

What the model did: It had only the 7 skills of the main agent, without the worked example. It found the `run_task.sh`
arguments by itself after six wrong calls, picked the state, and restarted the run with other chunk
and sample sizes when it ran out of GPU memory on the shared node. `run_task.sh` then trained,
measured twice with the verifier, combined and ran logpsi-check.

What I did: I wrote the loop and the skills, chose the instance and the time budget. Nothing beyond the loop itself. The model hit its step limit before writing a report; the loop's
file check (`results/.../agent/report.md`) is what records the verifier result.

The target was picked by me as a control: our main agent already holds a lower energy on it.

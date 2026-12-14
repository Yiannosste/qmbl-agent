---
name: verify-entry
description: Measure a trained state with the leaderboard's verifier and read its gates. Use before calling anything a record.
---
# Verify an entry

The verifier is pinned: `github.com/quantum-many-body-leaderboard/verifier` at commit `8462983`.

## Steps

1. `nqs/vscore.sh NAME INSTANCE STATE 1`, then seed 2. Each run is one measurement at the frozen budget:
   parallel tempering, 256 chains, 16 replicas, 4096 burn-in sweeps, 65,536 samples.
2. `nqs/lpcheck.sh`: the verifier reloads the checkpoint and compares log psi on saved configurations.
3. `op_verify.py combine` on the two scorecards. It returns `verified` and `new_record`.
   A record needs a gain above 2 sigma, with our error and the bar's error added in quadrature.
   `tools/mksub.py` runs this step.

## Read the scorecard

- `qualified: true` means no gate failed and the full budget was used. `warn` is allowed, `fail` is not.
- `rhat` passes below 1.01, warns up to 1.05, fails above. It is taken on the local energy and on log|psi|.
- `tails` and `modes` warn on heavy-tailed local energies or on chains that sit at high |psi|. They are a
  flag to report, not a stop.

## Lessons

- **Never score with a reduced budget.** With 16,384 samples each chain has 64 steps and R-hat on log|psi|
  came out at 1.14. The same state passed at the full budget.
- **Scoring restarts from zero** after a node eviction. Give each seed its own lane and keep the node quiet:
  Shastry-Sutherland at 144 sites took 32 minutes alone and 2.4 hours next to three training runs.
- **The maintainers measure again** with their own seeds. A state at R-hat 1.04 passed here twice and can
  still fail there. Report that risk with the entry.
- The verifier's energy and NetKet's own estimate agree within about one sigma. Quote the verifier's.

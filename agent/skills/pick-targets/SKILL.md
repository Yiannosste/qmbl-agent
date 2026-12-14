---
name: pick-targets
description: Choose which open QMBL instances to attack. Use at the start of a run and whenever a lane frees up.
---
# Pick targets

The list of open problems is data, not a web page. Clone
`github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard`. Each instance is
`data/<model>/<id>.json`. The script `scripts/targets.mjs` of the open-problems repository builds the list of
open instances with their bars and says if the verifier supports each one. In December 2026 that was 1480
open instances, 788 of them supported.

## What makes a good target

Rank by expected records per GPU-hour, then by how much a record means.

- **Who set the bar, and when.** A Gutzwiller state from 2010 or a small network from 2022 leaves room.
  A vision transformer or RBM with Lanczos steps from the last two years usually does not.
- **How far the bar is from exact.** If an exact or extrapolated energy is known, the gap is the room you have.
- **The bar's own error bar.** A record needs a gain above 2 sigma, with both errors combined. If the bar's
  sigma is larger than its distance to the exact energy, no method can win. Skip it.
- **What a verification costs.** The verifier draws 65,536 samples whatever the size. At 144 sites one seed
  takes 20 to 35 minutes on a quiet A100, and several times longer on a shared one. Budget it before
  you train a 256-site state.
- **Is anyone else on it.** Check the open pull requests of the open-problems repository.

## Route

- Periodic lattice, spins: neural state on the GPU.
- Open lattice, up to about 12 x 12 spins or 6 x 8 t-J: DMRG on CPU. The verifier contracts an MPS exactly,
  so there is no sampling noise and a gain of 1e-4 is enough.

## What the first run found

- Won: J1-J2 6x6 at J2 = 0.35, Heisenberg honeycomb 7x7, Heisenberg triangular 12x12, Shastry-Sutherland
  12x12 at J = 0.7, and 15 open-lattice instances with DMRG.
- Not winnable: J1-J2 honeycomb 7x7 at J2 = 0.2. The bar is -0.4538(4) and the exact energy is near -0.4544.
- Too tight for one night: periodic J1-J2 10x10 at J2 >= 1, periodic 8x8 near J2 = 1, TFIM 11x11 away from
  h = 2.8 to 3.0, Hubbard (bars from DMRG with bond dimension above 4000).

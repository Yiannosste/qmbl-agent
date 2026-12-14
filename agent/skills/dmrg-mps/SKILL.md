---
name: dmrg-mps
description: Get a matrix product state for an open-lattice instance with DMRG and export it for the verifier. Use for open boundaries.
---
# DMRG to an MPS entry

The leaderboard accepts an MPS as an HDF5 file and contracts it exactly. So the energy has no error bar, and
any gain above the bar's 2 sigma counts.

## Pipeline

1. Take the Hamiltonian terms from the verifier itself (`qrec_verify.mps.hamiltonian_terms(instance)`). Then
   DMRG and the verifier cannot disagree on a bond.
2. Run two-site DMRG in block2 with the largest symmetry the model has. Sites follow a snake path.
   - Heisenberg and J1-J2: SU(2), `dmrg/dmrg_b2.py`
   - t-J: U(1) x U(1) with three-state sites (`dmrg_tj.py`), or SU(2) x U(1) (`dmrg_tj2.py`)
   - Transverse-field Ising: Z2 in the x basis, rotated back on export (`dmrg_tfim.py`)
3. Grow the bond dimension in stages. Each stage sweeps with noise and ends with three sweeps without.
4. Export dense tensors in the S^z basis to the leaderboard's HDF5 format.
5. Score with `dmrg/verify.sh` (`op_verify.py mps-score --variance no`).

## Limits

- The verifier's cost grows as the cube of the dense bond dimension, and that is about four times the number
  of SU(2) multiplets. A dense dimension of 2200 on 8 x 8 took 33 minutes.
- The variance step does not fit in 15 GB. Switch it off. On the larger files the sampling gate is skipped
  for the same reason: the status is `warn`, the entry stays qualified. Say so in the entry.
- TeNPy was far too slow for these sizes. block2 was not.

## Where it won and where it did not

Won: open J1-J2 at 8x8, 10x10 and 12x12 away from J2 = 0.3 to 0.5, t-J 4x8 and 6x8, open TFIM at h near 3.
Not on a 4-core box: J1-J2 10x10 at J2 = 0.3 and 0.5 (needs more bond dimension than the verifier can hold),
t-J 8x8, open triangular 14x14 (D = 300 gives -0.5066 against a bar of -0.5138), Hubbard.

A gain smaller than half a unit of the bar's last digit is a tie, not a record. Leave it out.

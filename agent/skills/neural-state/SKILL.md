---
name: neural-state
description: Write a variational state for a periodic spin lattice in the verifier's flax format. Use before any GPU run.
---
# Neural state

The verifier loads `file.py:NAME`. `NAME(instance)` returns a flax module that maps spins x (int8, +-1) to
log psi (complex128). The parameters come from a msgpack file. All states live in `nqs/states.py`.

## Recipe

log psi(x) = GCNN(x) + i * phase(x)

- **GCNN**: NetKet's group-convolutional network over the full space group of the lattice, complex
  parameters, 4 to 6 layers of 8 feature maps. That is 56,000 to 114,000 parameters at 98 to 144 sites.
- **phase(x)**: a fixed prefactor with the sign structure of the nearby ordered phase. The network then only
  learns the deviation. Without it the run stalls: Shastry-Sutherland without the Marshall sign never came
  close to the bar.

| Lattice | Prefactor | Symmetry group of the network |
|---|---|---|
| Square, Neel side | Marshall sign: pi times the number of up spins on one sublattice | translations and C4v |
| Square, stripe side | pi times the up spins on every second row | translations and D2 |
| Honeycomb | Marshall sign on one sublattice | translations and C6v |
| Triangular | 2 pi / 3 times the sum of the three-sublattice colours of the up spins | translations and C3, which keep the colours |
| Shastry-Sutherland | Marshall sign of the square lattice | every site permutation that keeps both bond types |

The triangular prefactor needs L to be a multiple of 3.

## Checks before training

1. The bonds of your lattice equal the verifier's bonds for this instance. `train.py` asserts it for square
   and triangular lattices. For the others, compare the two bond lists before the first run.
2. log psi is invariant under the symmetry group to 1e-12.
3. On a 16-site cluster the trained state agrees with exact diagonalisation (`train.py --small`).
4. The verifier's local-energy check passes on the first block of samples. In our runs the largest
   difference was near 1e-11.

A state that passes these four has the right Hamiltonian and the right symmetry. Only then spend GPU time.

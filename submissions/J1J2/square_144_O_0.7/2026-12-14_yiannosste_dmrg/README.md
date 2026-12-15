# DMRG matrix product state (QMBL agent) on J1J2/square_144_O_0.7

A matrix product state for the spin-1/2 J1-J2 model on this lattice, optimised by two-site DMRG in block2 with SU(2) spin symmetry (450 multiplets kept, total spin 0). The sites follow a snake path through the lattice. After the last sweep the state is expanded to the S^z basis and written as dense tensors in the qmbl-mps format (largest bond dimension 1996).

The Hamiltonian terms are read from the verifier's own bond lists (`qrec_verify.mps.hamiltonian_terms`), so DMRG
and the verifier use the same bonds. The bond dimension grows in stages; each stage runs sweeps with noise and ends
with three sweeps without noise. The script is `dmrg/dmrg_b2.py` in https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The
checkpoint is the HDF5 file `state_D450.h5` (gzip-compressed datasets, sha256 in `metadata.yaml`).

## Measurement

`energy_per_site` is the energy of the stored tensors, computed by block2 as <psi|H|psi>/<psi|psi> after the last
sweep. It is deterministic, so there is no error bar. On our side `op_verify.py mps-score --variance no`
(op-verify 1 (qrec_verify v1.11), seed 1) contracted the file exactly and gave -0.4792436971 per site, status
`warn`, `qualified: true`, gates that did not pass: sampling (warn). The variance step was switched off because it does not fit in
15 GB of memory. The raw output of DMRG and of the verifier is in `log.txt`.

The energy to beat on this instance is -0.4784775 +- 2.5e-05 per site (VMC (ANTN), Chen 2023).

## AI involvement

The agent in this repository chose the instance, wrote the DMRG and export scripts, ran them on CPU and measured
the state with the verifier. I set the goal and approved the submission.

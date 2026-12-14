# DMRG matrix product state (QMBL agent) on TFIsing/square_121_O_2.9

A matrix product state for the transverse-field Ising model on this lattice, optimised by two-site DMRG in block2 with the Z2 symmetry of the model (the parity prod_i sigma^x_i, even sector) and bond dimension 400. DMRG works in the sigma^x basis; on export each tensor is rotated to the sigma^z basis. The sites follow a snake path through the lattice (largest bond dimension 400).

The Hamiltonian terms are read from the verifier's own bond lists (`qrec_verify.mps.hamiltonian_terms`), so DMRG
and the verifier use the same bonds. The bond dimension grows in stages; each stage runs sweeps with noise and ends
with three sweeps without noise. The script is `dmrg/dmrg_tfim.py` in https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The
checkpoint is the HDF5 file `state_D400.h5` (gzip-compressed datasets, sha256 in `metadata.yaml`).

## Measurement

`energy_per_site` is the energy of the stored tensors, computed by block2 as <psi|H|psi>/<psi|psi> after the last
sweep. It is deterministic, so there is no error bar. On our side `op_verify.py mps-score --variance no`
(op-verify 1 (qrec_verify v1.11), seed 1) contracted the file exactly and gave -3.0807431589 per site, status
`pass`, `qualified: true`, all gates pass. The variance step was switched off because it does not fit in
15 GB of memory. The raw output of DMRG and of the verifier is in `log.txt`.

The energy to beat on this instance is -3.08073 per site (PEPS full update, Lubasch 2014).

## AI involvement

The agent in this repository chose the instance, wrote the DMRG and export scripts, ran them on CPU and measured
the state with the verifier. I set the goal and approved the submission.

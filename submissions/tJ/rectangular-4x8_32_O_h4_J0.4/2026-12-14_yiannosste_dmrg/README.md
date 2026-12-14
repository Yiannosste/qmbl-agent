# DMRG matrix product state (QMBL agent) on tJ/rectangular-4x8_32_O_h4_J0.4

A matrix product state for the t-J model on this lattice, optimised by two-site DMRG in block2 with U(1) x U(1) symmetry (particle number and S^z) and bond dimension 1500. Each site has three states (empty, up, down), so no state with a doubly occupied site is ever built. The sites follow a snake path across the short axis. The tensors are written densely in the `electron` basis of the qmbl-mps format, with zeros on the doubly occupied index (largest bond dimension 1500).

The Hamiltonian terms are read from the verifier's own bond lists (`qrec_verify.mps.hamiltonian_terms`), so DMRG
and the verifier use the same bonds. The bond dimension grows in stages; each stage runs sweeps with noise and ends
with three sweeps without noise. The script is `dmrg/dmrg_tj.py` in https://github.com/Yiannosste/qmbl-agent (Apache-2.0). The
checkpoint is the HDF5 file `state_D1500.h5` (gzip-compressed datasets, sha256 in `metadata.yaml`).

## Measurement

`energy_per_site` is the energy of the stored tensors, computed by block2 as <psi|H|psi>/<psi|psi> after the last
sweep. It is deterministic, so there is no error bar. On our side `op_verify.py mps-score --variance no`
(op-verify 1 (qrec_verify v1.11), seed 1) contracted the file exactly and gave -0.5921438541 per site, status
`pass`, `qualified: true`, all gates pass. The variance step was switched off because it does not fit in
15 GB of memory. The raw output of DMRG and of the verifier is in `log.txt`.

The energy to beat on this instance is -0.5905 +- 1e-05 per site (VMC (fPEPS), Dong 2020).

## AI involvement

The agent in this repository chose the instance, wrote the DMRG and export scripts, ran them on CPU and measured
the state with the verifier. I set the goal and approved the submission.

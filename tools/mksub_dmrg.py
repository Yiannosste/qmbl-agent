"""Write the submission folder of every DMRG record, in the format of the open-problems repository.
It reads results/<id>/ (summary.json, the verifier's scorecard, the DMRG log) and writes
submissions/<model>/<instance>/<date>_<team>_dmrg/. Usage: python tools/mksub_dmrg.py"""
import json, glob, os
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"; SRC = REPO + "results/"
TEAM = os.environ.get("TEAM", "yiannosste"); CONTACT = os.environ.get("CONTACT", "https://github.com/Yiannosste")
GH = os.environ.get("GH_REPO", "Yiannosste/qmbl-agent"); COMMIT = os.environ.get("CODE_COMMIT", "COMMIT_SHA_TO_FILL")
AI_MODEL = os.environ.get("AI_MODEL", "AI_MODEL_TO_FILL"); DATE = os.environ.get("DATE", "2026-12-14")
SYSTEM = "DMRG matrix product state (QMBL agent)"
WHAT = {
 "dmrg_b2.py": "A matrix product state for the spin-1/2 {model} model on this lattice, optimised by two-site DMRG in block2 with SU(2) spin symmetry ({D} multiplets kept, total spin 0). The sites follow a snake path through the lattice. After the last sweep the state is expanded to the S^z basis and written as dense tensors in the qmbl-mps format (largest bond dimension {chi}).",
 "dmrg_tj.py": "A matrix product state for the t-J model on this lattice, optimised by two-site DMRG in block2 with U(1) x U(1) symmetry (particle number and S^z) and bond dimension {D}. Each site has three states (empty, up, down), so no state with a doubly occupied site is ever built. The sites follow a snake path across the short axis. The tensors are written densely in the `electron` basis of the qmbl-mps format, with zeros on the doubly occupied index (largest bond dimension {chi}).",
 "dmrg_tj2.py": "A matrix product state for the t-J model on this lattice, optimised by two-site DMRG in block2 with SU(2) spin and U(1) particle-number symmetry ({D} multiplets kept, total spin 0). Each site has an empty state and a spin-1/2 doublet, so no state with a doubly occupied site is ever built. The sites follow a snake path across the short axis. After the last sweep the state is expanded to the S^z basis with Clebsch-Gordan coefficients and written as dense tensors in the `electron` basis of the qmbl-mps format, with zeros on the doubly occupied index (largest bond dimension {chi}).",
 "dmrg_tfim.py": "A matrix product state for the transverse-field Ising model on this lattice, optimised by two-site DMRG in block2 with the Z2 symmetry of the model (the parity prod_i sigma^x_i, even sector) and bond dimension {D}. DMRG works in the sigma^x basis; on export each tensor is rotated to the sigma^z basis. The sites follow a snake path through the lattice (largest bond dimension {chi}).",
}
n = 0
for sf in sorted(glob.glob(SRC + "*/summary.json")):
    s = json.load(open(sf)); iid = s["instance_id"]; d = os.path.dirname(sf) + "/"
    if s.get("status") != "record": continue
    script = s["script"]
    D = s["dmrg_D"]; chi = s["dense_chi_max"]; model = iid.split("/")[0]
    threads = 1 if script == "dmrg_tfim.py" else 3
    core_h = ((s["dmrg_wall_s_cumulative"] or 0) * threads + s["verifier_wall_s"]) / 3600
    sc = json.load(open(d + f"score_D{D}_seed1.json"))
    bad = [g for g in sc["gates"] if g["status"] != "pass"]
    gates = "all gates pass" if not bad else "gates that did not pass: " + "; ".join(f"{g['name']} ({g['status']})" for g in bad)
    sd = REPO + f"submissions/{iid}/{DATE}_{TEAM}_dmrg/"; os.makedirs(sd, exist_ok=True)
    fid = iid.replace("/", "__")
    open(sd + "metadata.yaml", "w").write(f'''system: "{SYSTEM}"
team: "{TEAM}"
contact: "{CONTACT}"
ai_involvement: "ai"
ai_model: "{AI_MODEL}"
harness: "Claude Code"
instance: "{iid}"
energy_per_site: {s["energy_per_site"]:.10f}
sigma_per_site: null
sigma_method: "deterministic"
samples: null
state:
  framework: "mps"
  entry_point: null
  build: null
  kernel: null
  code_url: "https://github.com/{GH}/tree/{COMMIT}"
  checkpoint_url: "https://zenodo.org/records/25199641/files/{iid.replace("/", "__")}__state_D{D}.h5?download=1"
  checkpoint_sha256: "{s["sha256"]}"
  licence: "Apache-2.0"
compute:
  hardware: "4 shared CPU cores, 15 GB RAM (cloud container)"
  gpu_hours: null
  cpu_core_hours: {core_h:.1f}
  notes: "DMRG up to D = {D} took {s["dmrg_wall_s_cumulative"]} s of wall time on {threads} thread{"s" if threads > 1 else ""} that shared the cores with other runs; our own mps-score took {s["verifier_wall_s"]:.0f} s on 1 thread"
paper: null
date: "{DATE}"
''')
    open(sd + "README.md", "w").write(f'''# {SYSTEM} on {iid}

{WHAT[script].format(model="J1-J2" if model == "J1J2" else model, D=D, chi=chi)}

The Hamiltonian terms are read from the verifier's own bond lists (`qrec_verify.mps.hamiltonian_terms`), so DMRG
and the verifier use the same bonds. The bond dimension grows in stages; each stage runs sweeps with noise and ends
with three sweeps without noise. The script is `dmrg/{script}` in https://github.com/{GH} (Apache-2.0). The
checkpoint is the HDF5 file `state_D{D}.h5` (gzip-compressed datasets, sha256 in `metadata.yaml`).

## Measurement

`energy_per_site` is the energy of the stored tensors, computed by block2 as <psi|H|psi>/<psi|psi> after the last
sweep. It is deterministic, so there is no error bar. On our side `op_verify.py mps-score --variance no`
({sc["verifier"]}, seed 1) contracted the file exactly and gave {sc["energy_per_site"]:.10f} per site, status
`{sc["status"]}`, `qualified: {str(sc["qualified"]).lower()}`, {gates}. The variance step was switched off because it does not fit in
15 GB of memory. The raw output of DMRG and of the verifier is in `log.txt`.

The energy to beat on this instance is {s["bar"]}{f" +- {s['bar_sigma']:g}" if s["bar_sigma"] else ""} per site ({s["bar_method"]}).

## AI involvement

The agent in this repository chose the instance, wrote the DMRG and export scripts, ran them on CPU and measured
the state with the verifier. I set the goal and approved the submission.
''')
    log = f"# block2 DMRG log (python {script} instance.json OUT D1,D2,...). RESULT lines: energy of the stored state after each stage.\n"
    log += open(d + "dmrg_log.txt").read()
    for vf in sorted(glob.glob(d + f"verify_D{D}_seed*.txt")):
        log += f"\n# op_verify.py mps-score --variance no ({os.path.basename(vf)})\n" + open(vf).read()
    log += "\n# scorecard (scalars)\n" + json.dumps({k: v for k, v in sc.items() if not isinstance(v, (list, dict))}) + "\n"
    open(sd + "log.txt", "w").write(log)
    n += 1; print(iid, f"{s['energy_per_site']:.8f}", "->", sd)
print(n, "submission folders")

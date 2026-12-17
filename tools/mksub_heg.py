# mksub_heg.py: build the electron-gas entries (HEG2D) from results/ and checkpoints/ in this repository.
# Each run has results/<id>/: train.log, history.json, measure.json (training code), score_1.json and
# score_2.json (op_verify.py score, seeds 1 and 2), entry.json (op_verify.py combine), configs.npz and
# logpsi_check.txt. The energy in the metadata is the verifier's combine.
# Environment: CODE_COMMIT, AI_MODEL, TEAM, CONTACT, GH_REPO, DATE.
import glob, hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..") + "/"
TEAM = os.environ.get("TEAM", "yiannosste"); CONTACT = os.environ.get("CONTACT", "https://github.com/Yiannosste")
GH = os.environ.get("GH_REPO", "Yiannosste/qmbl-agent"); COMMIT = os.environ.get("CODE_COMMIT", "COMMIT_SHA_TO_FILL")
AI_MODEL = os.environ.get("AI_MODEL", "AI_MODEL_TO_FILL"); DATE = os.environ.get("DATE", "2026-12-17")
VER = "922cbd9"
E = json.load(open(os.path.join(HERE, "entries.json")))

# How each state was trained. The runs ran on a low-priority node, so several were cut by evictions and
# went on from the last saved parameters. train.log and history.json hold the last run only.
HOW = {
    "square_21_P_21_0_30": "a first run of 360 steps on a CPU, then 1,500 steps on the GPU with 4,096 walkers",
    "square_57_P_57_0_30": "1,020 steps from the default start with 2,048 walkers (cut by an eviction), then 300 more with half the step size",
    "square_113_P_113_0_30": "about 1,180 steps in four runs with 1,024 walkers, each from the last saved parameters of the one before (evictions and a memory limit split it)",
    "square_57_P_57_0_20": "a warm start from our 57-electron state at rs = 30, several hundred steps in runs cut by evictions, then a last run of 200 steps",
    "square_57_P_57_0_40": "a warm start from our 57-electron state at rs = 30, several hundred steps in runs cut by evictions, then a last run of 200 steps",
    "square_69_P_69_0_30": "a warm start from our 57-electron state at rs = 30 (the parameters do not depend on N), 330 steps, then 200 more",
    "square_57_P_57_0_10": "a warm start from our 57-electron state at rs = 20, then 600 steps",
    "square_69_P_69_0_20": "a warm start from our 57-electron state at rs = 20, then 600 steps",
    "square_37_P_37_0_40": "a warm start from our 57-electron state at rs = 40, then 600 steps",
}


def gates(sc):
    bad = [g for g in sc["gates"] if g["status"] != "pass"]
    return "all gates pass" if not bad else "gates that did not pass: " + "; ".join(
        f"`{g['name']}` ({g['status']}: {g['detail']})" for g in bad)


for key, e in E.items():
    if e.get("method") != "neural-backflow":
        continue
    iid = e["instance"]; fid = iid.replace("/", "__"); inst = iid.split("/")[1]
    rd = REPO + f"results/{fid}/"
    ent = json.load(open(rd + "entry.json")); m = json.load(open(rd + "measure.json"))
    sc = [json.load(open(rd + f"score_{k}.json")) for k in (1, 2)]
    if not (ent.get("verified") and ent.get("new_record")):
        print("skip", iid, "not verified"); continue
    n = sc[0]["dof"]
    ck = open(REPO + f"checkpoints/{fid}.npz", "rb").read(); sha = hashlib.sha256(ck).hexdigest()
    lp = open(rd + "logpsi_check.txt").read()
    log = open(rd + "train.log").read()
    secs = [int(x) for x in re.findall(r" (\d+)s$", log, re.M)]
    tr_h = (secs[-1] if secs else 0) / 3600; sc_h = sum(s["wall_s"] for s in sc) / 3600
    E_, S_ = ent["energy_per_site"], ent["sigma_per_site"]; N_ = sum(x["n_samples"] for x in ent["measurements"])
    sd = REPO + f"submissions/{iid}/{DATE}_{TEAM}_{e['method']}/"; os.makedirs(sd, exist_ok=True)
    open(sd + "metadata.yaml", "w").write(f'''system: "{e['system']}"
team: "{TEAM}"
contact: "{CONTACT}"
ai_involvement: "ai"
ai_model: "{AI_MODEL}"
harness: "Claude Code"
instance: "{iid}"
energy_per_site: {E_:.8f}
sigma_per_site: {S_:.10f}
sigma_method: "chains"
samples: {N_}
state:
  framework: "jax"
  entry_point: "{e['state']}"
  build: null
  kernel: null
  code_url: "https://github.com/{GH}/tree/{COMMIT}"
  checkpoint_url: "https://github.com/{GH}/raw/{COMMIT}/checkpoints/{fid}.npz"
  checkpoint_sha256: "{sha}"
  licence: "Apache-2.0"
compute:
  hardware: "1x NVIDIA A100 80GB (Azure NC24ads A100 v4, low priority), shared by up to four runs"
  gpu_hours: {tr_h + sc_h:.1f}
  cpu_core_hours: null
  notes: "last training run {tr_h:.1f} h and 2 verifier scores {sc_h:.1f} h, on a GPU shared with other runs; earlier runs of the same state are not counted"
paper: null
date: "{DATE}"
''')
    runs = " and ".join(f"{s['energy_per_site']:.8f} +- {s['sigma_per_site']:.1e} (seed {s['seed']})" for s in sc)
    stat = " ".join(f"Seed {s['seed']}: status `{s['status']}`, `qualified: {str(s['qualified']).lower()}`, {gates(s)}." for s in sc)
    me, ms = m["energy_total"] / n, m["sigma_total"] / n
    z = abs(me - E_) / (ms ** 2 + S_ ** 2) ** 0.5
    open(sd + "README.md", "w").write(f'''# {e['system']} on {iid}

A neural Slater-Jastrow-backflow state for the 2D electron gas, {n} electrons in the square cell of the
instance, Gamma twist. The electrons first move to backflow positions y_i = r_i + sum_j eta(f_ij) s_ij,
where s_ij is the periodic displacement and eta a small network of the pair features (periodic distance,
cos of the displacement, same spin or not). The Slater determinants of closed-shell plane waves are taken at
the y_i. The Jastrow factor has the exact cusp (1 for opposite spins, 1/3 for equal spins in 2D) times
r / (1 + r / F), plus (r / L)^2 times a second small network of the same features. 741 parameters, the same
count for every N, so a state trained at one N or rs is a starting point for another.

It was trained by variational Monte Carlo with stochastic reconfiguration on the verifier's own local energy
(Ewald sum and kinetic energy from `qrec_verify/continuum.py` at {VER}): {HOW[inst]}. Each step uses all-electron
Gaussian Metropolis moves and a trust region on the update.
Code and checkpoint: https://github.com/{GH} (Apache-2.0), state in `heg/nbf.py`, training in `heg/train.py`,
with the last training log and our verifier scores under `results/{fid}/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's, per electron. `op_verify.py score` at {VER}, 65,536 samples
per seed, gave {runs}. `op_verify.py combine` of the two gave {E_:.8f} +- {S_:.1e}, `verified: true`,
`new_record: true`. `samples` counts both runs. The verifier ran the state in a plain child process
(`QMBL_CHILD_SANDBOX=0`), since the cloud container does not allow user namespaces.

{stat}

For comparison, the training code measured {me:.8f} +- {ms:.1e} per electron after training ({m.get('blocks', 150)} blocks of
the mean local energy over all walkers, blocking error). The two differ by {z:.1f} sigma.

The raw output is in `log.txt`, together with the output of `op_verify.py logpsi-check`.

The energy to beat on this instance is {e['bar']} per electron.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.
''')
    out = "# last training run (python heg/train.py)\n" + log
    out += "\n# measurement by the training code after training (measure.json)\n" + json.dumps(m) + "\n"
    for s in sc:
        out += (f"\n# op_verify.py score, seed {s['seed']}: E/electron {s['energy_per_site']:.8f} +- {s['sigma_per_site']:.1e}, "
                f"status {s['status']}, qualified {s['qualified']}, {s['n_samples']} samples, {s['wall_s'] / 60:.1f} min\n")
    out += "\n# op_verify.py combine\n" + json.dumps({k: v for k, v in ent.items() if not isinstance(v, (list, dict))}) + "\n"
    out += "\n# op_verify.py logpsi-check (16 random configurations, configs.npz)\n" + lp
    open(sd + "log.txt", "w").write(out)
    print(iid, f"{E_:.8f} +- {S_:.1e}", "bar", e["bar"], "->", sd)

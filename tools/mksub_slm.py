# mksub_slm.py: turn the verified runs of the small-model agents (agent/slm/) into leaderboard entries.
# Same layout as mksub.py, but each entry is its own system (the model that drove the agent), so its
# checkpoint and results get a suffix and never overwrite the entry of the main agent on that instance.
# It writes checkpoints/<id>__<tag>.msgpack, results/<id>__<tag>/ (with the agent's notes, report and
# transcript under agent/) and submissions/<model>/<instance>/<date>_<team>_<method>/.
# Environment: CODE_COMMIT (the commit that holds the checkpoints), DATE.
import sys, os, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cloud"))
import azjob
REPO = os.path.join(HERE, "..") + "/"
GH = "Yiannosste/qmbl-agent"
COMMIT = os.environ.get("CODE_COMMIT", "COMMIT_SHA_TO_FILL")
DATE = os.environ.get("DATE", "2026-12-15")
VER = "8462983"

MISTRAL = "Mistral Small 3.1 (mistral-small-2503)"
OSS = "gpt-oss-120b"
RUNS = {
    "mistral-j36": dict(
        run="slm_mistral5_slm_j36", agent="mistral5", instance="J1J2/square_36_P_0.35", state="sq_l4f8",
        model=MISTRAL, method="gcnn-mistral-small", skills=8,
        system="GCNN with sign-rule prefactor (QMBL agent driven by Mistral Small 3.1)",
        entry="entry.json", bar="-0.54134(1) (VMC, Gutzwiller, Becca et al. 2010)",
        state_text="NetKet's `GCNN` over the full space group of the periodic 6 x 6 lattice (translations and C4v) times the\n"
                   "Marshall sign, 4 layers of 8 feature maps, 55,616 parameters (`sq_l4f8`).",
        model_did="It read the skills, picked `states.py:sq_l4f8`, and ran `run_task.sh` (training, two verifier measurements,\n"
                  "combine, logpsi-check). Its first call had a chunk size larger than the samples per step; it read the\n"
                  "error and fixed it. It then ran two more verifier measurements of its own with `vscore.sh`.",
        loop_did="Nothing beyond the loop itself. Every command on the node was the model's.",
        caveat="The 8th skill (`agent/slm/skills_extra/run-on-node`) holds a worked example on this very instance, with the\n"
               "state name and the training options. So this entry shows that the model can follow a recipe end to end,\n"
               "not that it found one."),
    "oss-j36": dict(
        run="slm_oss120b_J1J2_36", agent="oss120b", instance="J1J2/square_36_P_0.35", state="sq_stripe_l6f8",
        model=OSS, method="gcnn-gpt-oss-120b", skills=7,
        system="GCNN with sign-rule prefactor (QMBL agent driven by gpt-oss-120b)",
        entry="entry.json", bar="-0.54134(1) (VMC, Gutzwiller, Becca et al. 2010)",
        state_text="NetKet's `GCNN` on the periodic 6 x 6 lattice times a fixed sign prefactor, 6 layers of 8 feature maps,\n"
                   "46,416 parameters (`sq_stripe_l6f8`). The model picked the stripe sign rule, which fits large J2; at\n"
                   "J2 = 0.35 the Marshall rule is the natural one. The network learned past it anyway.",
        model_did="It had only the 7 skills of the main agent, without the worked example. It found the `run_task.sh`\n"
                  "arguments by itself after six wrong calls, picked the state, and restarted the run with other chunk\n"
                  "and sample sizes when it ran out of GPU memory on the shared node. `run_task.sh` then trained,\n"
                  "measured twice with the verifier, combined and ran logpsi-check.",
        loop_did="Nothing beyond the loop itself. The model hit its step limit before writing a report; the loop's\n"
                 "file check (`results/.../agent/report.md`) is what records the verifier result.",
        caveat="The target was picked by me as a control: our main agent already holds a lower energy on it."),
    "mistral-hc7": dict(
        run="slm_mistral_two_slm_honeycomb_7x7", agent="mistral_two", instance="Heisenberg/honeycomb-7x7_98_P",
        state="hc_l4f8", model=MISTRAL, method="gcnn-mistral-small", skills=8,
        system="GCNN with sign-rule prefactor (QMBL agent driven by Mistral Small 3.1)",
        entry="entry_s1s3.json", bar="-0.5421(4) (VMC, LCN, Fu et al. 2022)",
        state_text="A group-convolutional state on the periodic honeycomb 7 x 7 lattice (98 sites) times the Marshall sign,\n"
                   "4 layers of 8 feature maps, 113,712 parameters (`hc_l4f8`).",
        model_did="This instance is not in the worked example. The model picked `states.py:hc_l4f8` from the code, fixed two\n"
                  "chunk-size errors of its own, and trained from NetKet's default initialisation (energy -0.380 at\n"
                  "step 0). `run_task.sh` measured seed 1. The model then spent steps on things that did not help (it\n"
                  "tried to install Node.js) and stopped before the second measurement.",
        loop_did="I ran the second measurement (seed 2) and the combine through the job queue. Seed 2 failed the\n"
                 "thermalisation gate (MSER cut 13.7 %, z -3.03), so `combine` of seeds 1 and 2 said `verified: false`.\n"
                 "I then ran a third measurement (seed 3). `energy_per_site` is the combine of seeds 1 and 3. All three\n"
                 "scorecards are in `results/`.",
        caveat="The target was picked by me, knowing our main agent had already beaten the bar on it."),
}

def gates(sc):
    bad = [g for g in sc["gates"] if g["status"] != "pass"]
    return "all gates pass" if not bad else "; ".join(f"`{g['name']}` {g['status']} ({g['detail']})" for g in bad)

def wall(h):
    s = 0.0; prev = None
    for x in h:
        if prev is not None and x["t"] > prev and x["it"] > 0: s += x["t"] - prev
        prev = x["t"]
    return s

def main(tag):
    e = RUNS[tag]; iid = e["instance"]; fid = iid.replace("/", "__") + "__" + tag
    run = e["run"]
    blob = {n.split("/")[-1]: azjob.get(n) for n, _ in azjob.ls(f"runs/{run}/")}
    rd = REPO + f"results/{fid}/"; os.makedirs(rd + "agent", exist_ok=True)
    for f, b in blob.items():
        if f in ("params.msgpack", "saved.json") or f.endswith(".log") and f != "train.log": continue
        if f == "entry.json" and e["entry"] != "entry.json": f = "entry_s1s2.json"
        open(rd + f, "wb").write(b)
    for n, _ in azjob.ls(f"agent/{e['agent']}/"):
        f = n.split("/")[-1]
        if f in ("notes.md", "report.md", "meta.json", "transcript.jsonl"): open(rd + "agent/" + f, "wb").write(azjob.get(n))
    ck = blob["params.msgpack"]; sha = hashlib.sha256(ck).hexdigest()
    open(REPO + f"checkpoints/{fid}.msgpack", "wb").write(ck)
    ent = json.loads(blob[e["entry"]]); m = json.loads(blob["measure.json"]); h = json.loads(blob["history.json"])
    seeds = [x["seed"] for x in ent["measurements"]]
    sc = {s: json.loads(blob[f"score_{s}.json"]) for s in (1, 2, 3) if f"score_{s}.json" in blob}
    meta_a = json.loads(azjob.get(f"agent/{e['agent']}/meta.json"))
    tr_h = wall(h) / 3600; sc_h = sum(s["wall_s"] for s in sc.values()) / 3600
    tok = f"{meta_a['tokens_in']:,} input and {meta_a['tokens_out']:,} output tokens in {meta_a['steps']} agent steps"
    sd = REPO + f"submissions/{iid}/{DATE}_yiannosste_{e['method']}/"; os.makedirs(sd, exist_ok=True)
    open(sd + "metadata.yaml", "w").write(f'''system: "{e['system']}"
team: "yiannosste"
contact: "https://github.com/Yiannosste"
ai_involvement: "ai"
ai_model: "{e['model']}"
harness: "own loop (agent/slm/loop.py in the code repository), built with Claude Code"
instance: "{iid}"
energy_per_site: {ent['energy_per_site']:.8f}
sigma_per_site: {ent['sigma_per_site']:.7f}
sigma_method: "chains"
samples: {sum(x['n_samples'] for x in ent['measurements'])}
state:
  framework: "flax"
  entry_point: "nqs/states.py:{e['state']}"
  build: null
  kernel: null
  code_url: "https://github.com/{GH}/tree/{COMMIT}"
  checkpoint_url: "https://github.com/{GH}/raw/{COMMIT}/checkpoints/{fid}.msgpack"
  checkpoint_sha256: "{sha}"
  licence: "Apache-2.0"
compute:
  hardware: "1x NVIDIA A100 80GB (Azure NC24ads A100 v4, low priority), shared with other runs"
  gpu_hours: {tr_h + sc_h:.1f}
  cpu_core_hours: null
  notes: "{len(h)} SR steps in {tr_h:.1f} h and {len(sc)} verifier measurements in {sc_h:.1f} h on a shared GPU. The model ran on Azure AI Foundry (pay per token): {tok}."
paper: null
date: "{DATE}"
''')
    per = " ".join(f"Seed {s}: {sc[s]['energy_per_site']:.6f} +- {sc[s]['sigma_per_site']:.1e}, status `{sc[s]['status']}`, {gates(sc[s])}." for s in sorted(sc))
    open(sd + "README.md", "w").write(f'''# {e['system']} on {iid}

This entry tests one question: can a small open model drive the same agent as our main entry and reach a
verified energy below the bar? The state, the training code and the verifier are the same as in our main
entries; only the model that makes the decisions changes. Here it is {e['model']}, called through a plain
tool loop (`agent/slm/loop.py`) with the agent brief `agent/AGENT.md` and {e['skills']} skills.

{e['state_text']}

It was trained with NetKet's `VMC_SR` on the verifier's own Hamiltonian ({VER}), {len(h)} steps from NetKet's
default initialisation. Code and checkpoint: https://github.com/{GH} (Apache-2.0). The training history, all
verifier scorecards and the agent's notes, report and full transcript are under `results/{fid}/`.

## Measurement

`energy_per_site` and `sigma_per_site` are the verifier's: `op_verify.py combine` at {VER} of seeds
{" and ".join(map(str, seeds))}, 65,536 samples each, agreement {ent['agreement_sigmas']:.2f} sigma, `verified: {str(ent['verified']).lower()}`,
`new_record: {str(ent['new_record']).lower()}`. {per}
NetKet's own estimate after training was {m['energy_per_site']:.6f} +- {m['sigma_per_site']:.1e}. The raw output is in `log.txt`.

The energy to beat on this instance is {e['bar']} per site.

## AI involvement

What the model did: {e['model_did']}

What I did: I wrote the loop and the skills, chose the instance and the time budget. {e['loop_did']}

{e['caveat']}
''')
    log = "# training log (train.py; 'resumed' lines mark restarts after the low-priority node was evicted)\n" + blob["train.log"].decode()
    log += "\n# NetKet estimate after training (measure.json)\n" + json.dumps(m) + "\n"
    for s in sorted(sc): log += f"\n# op_verify.py score, seed {s}: E/site {sc[s]['energy_per_site']:.8f} +- {sc[s]['sigma_per_site']:.1e}, status {sc[s]['status']}, qualified {sc[s]['qualified']}, {sc[s]['n_samples']} samples, {sc[s]['wall_s']/60:.1f} min\n"
    log += f"\n# op_verify.py combine, seeds {seeds}\n" + json.dumps({k: v for k, v in ent.items() if not isinstance(v, (list, dict))}) + "\n"
    log += "\n# op_verify.py logpsi-check\n" + blob["logpsi_check.txt"].decode()
    open(sd + "log.txt", "w").write(log)
    print(tag, iid, ent["energy_per_site"], ent["verified"], ent["new_record"], sha[:12], "->", sd)

for t in (sys.argv[1:] or RUNS): main(t)

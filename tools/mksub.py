# mksub.py RUN [RUN ...]: turn a finished neural-state run into a leaderboard entry.
# It pulls the run from the blob store and writes
#   checkpoints/<id>.msgpack, results/<id>/..., submissions/<model>/<instance>/<date>_<team>_<method>/
# in the format of the open-problems repository. With two full verifier measurements it also runs the
# verifier's own `combine`, which says if the entry is verified and a new record. The energy in the metadata is
# then the verifier's, not the one of the training code.
# LOCAL=1 rebuilds the entry from results/ and checkpoints/ in this repository, without the blob store.
# Environment: VERIFIER (clone of the verifier), QMBL_DATA (clone of the leaderboard data), and
# TEAM, CONTACT, GH_REPO, CODE_COMMIT, AI_MODEL for the metadata.
import sys, os, json, hashlib
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,os.path.join(HERE,"..","cloud"))
REPO=os.path.join(HERE,"..")+"/"
TEAM=os.environ.get("TEAM","yiannosste"); CONTACT=os.environ.get("CONTACT","https://github.com/Yiannosste")
GH=os.environ.get("GH_REPO","Yiannosste/qmbl-agent"); COMMIT=os.environ.get("CODE_COMMIT","COMMIT_SHA_TO_FILL")
AI_MODEL=os.environ.get("AI_MODEL","AI_MODEL_TO_FILL"); DATE=os.environ.get("DATE","2026-12-14")
VER="8462983"
E=json.load(open(os.path.join(HERE,"entries.json")))

def train_seconds(h):
    s=0.0; prev=None
    for x in h:
        if prev is not None and x["t"]>prev and x["it"]>0: s+=x["t"]-prev
        prev=x["t"]
    return s

def gates(sc):
    bad=[g for g in sc["gates"] if g["status"]!="pass"]
    return "all gates pass" if not bad else "gates that did not pass: "+"; ".join(f"`{g['name']}` ({g['status']}: {g['detail']})" for g in bad)

def main(run):
    e=E[run]; iid=e["instance"]; fid=iid.replace("/","__")
    rd=REPO+f"results/{fid}/"
    if os.environ.get("LOCAL"):
        blob={f:open(rd+f,"rb").read() for f in os.listdir(rd)}
        blob["params.msgpack"]=open(REPO+f"checkpoints/{fid}.msgpack","rb").read()
        files=dict.fromkeys(blob)
    else:
        import azjob
        files={n.split("/")[-1]:n for n,_ in azjob.ls(f"runs/{run}/")}
        blob=None
    need=["params.msgpack","history.json","measure.json","train.log","configs.npz"]
    miss=[f for f in need if f not in files]
    if miss: sys.exit(f"{run}: missing {miss}")
    os.makedirs(rd,exist_ok=True); os.makedirs(REPO+"checkpoints",exist_ok=True)
    if blob is None: blob={f:azjob.get(files[f]) for f in files}
    ck=blob["params.msgpack"]; sha=hashlib.sha256(ck).hexdigest()
    open(REPO+f"checkpoints/{fid}.msgpack","wb").write(ck)
    # full-budget measurements only (a short test run fails the R-hat gate by construction); one file per seed
    cand=[f for f in ("score_full_1.json","score_full_2.json","score_full_3.json","score_1.json","score_2.json") if f in blob]
    good=[f for f in cand if json.loads(blob[f]).get("stop")=="budget" and json.loads(blob[f]).get("n_samples",0)>=65536]
    seen=set(); keep=[]
    for f in good:
        sd_=json.loads(blob[f]).get("seed",f)
        if sd_ in seen: continue
        seen.add(sd_); keep.append(f)
    for f in files:
        if f in("params.msgpack","saved.json","entry.json"): continue
        if f in cand and f not in keep: continue
        if f=="score.log" and not any(k in("score_1.json","score_2.json") for k in keep): continue
        open(rd+f,"wb").write(blob[f])
    m=json.loads(blob["measure.json"]); h=json.loads(blob["history.json"])
    sc=[json.loads(blob[f]) for f in keep]
    ent=None
    if len(sc)>=2:   # the verifier's own combine on the two measurements (CPU only)
        import subprocess, tempfile
        V=os.environ.get("VERIFIER","verifier")
        tmp=tempfile.mkdtemp(); ps=[]
        for i,c in enumerate(sc[:2]):
            p=os.path.join(tmp,f"s{i}.json"); json.dump(c,open(p,"w")); ps.append(p)
        inst=os.path.join(os.environ.get("QMBL_DATA","quantum-many-body-leaderboard"),"data",iid+".json")
        r=subprocess.run([sys.executable,"op_verify.py","combine","--instance-file",inst,*ps,"--out",os.path.join(tmp,"entry.json")],cwd=V,capture_output=True,text=True)
        if os.path.exists(os.path.join(tmp,"entry.json")):
            ent=json.load(open(os.path.join(tmp,"entry.json"))); json.dump(ent,open(rd+"entry.json","w"),indent=1)
        else: print("combine failed:", r.stdout[-300:], r.stderr[-300:])
    lp=blob.get("logpsi_check.txt",b"").decode()
    # The verifier decides: with a combine, the entry carries its energy and error bar. Without one it carries
    # the estimate of the training code, and the README of the entry says so.
    if ent: E_,S_,N_=ent["energy_per_site"],ent["sigma_per_site"],sum(x["n_samples"] for x in ent["measurements"])
    else: E_,S_,N_=m["energy_per_site"],m["sigma_per_site"],m["samples"]
    tr_h=train_seconds(h)/3600; sc_h=sum(s["wall_s"] for s in sc)/3600
    bar=e["bar"]
    sd=REPO+f"submissions/{iid}/{DATE}_{TEAM}_{e['method']}/"; os.makedirs(sd,exist_ok=True)
    meta=f'''system: "{e['system']}"
team: "{TEAM}"
contact: "{CONTACT}"
ai_involvement: "ai"
ai_model: "{AI_MODEL}"
harness: "Claude Code"
instance: "{iid}"
energy_per_site: {E_:.8f}
sigma_per_site: {S_:.7f}
sigma_method: "chains"
samples: {N_}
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
  hardware: "1x NVIDIA A100 80GB (Azure NC24ads A100 v4, low priority), shared by up to four runs"
  gpu_hours: {tr_h+sc_h:.1f}
  cpu_core_hours: null
  notes: "{len(h)} SR steps in {tr_h:.1f} h of wall time on a GPU shared with other runs{', and %d verifier scores in %.1f h'%(len(sc),sc_h) if sc else ''}"
paper: null
date: "{DATE}"
'''
    open(sd+"metadata.yaml","w").write(meta)
    nk=(f"NetKet's estimator after training, with the parameters fixed, gave {m['energy_per_site']:.6f} +- {m['sigma_per_site']:.1e}: "
        f"{m['samples']} samples from 1024 Metropolis chains, 4 sweeps discarded per chain, error of the mean from the chain\n"
        f"statistics (split R-hat {m['rhat']:.4f}).")
    runs=""
    if sc:
        runs=" and ".join(f"{s['energy_per_site']:.6f} +- {s['sigma_per_site']:.1e} (seed {s['seed']})" for s in sc)
        stat=" ".join(f"Seed {s['seed']}: status `{s['status']}`, `qualified: {str(s['qualified']).lower()}`, {gates(s)}." for s in sc)
    if ent:
        z=abs(m['energy_per_site']-E_)/(m['sigma_per_site']**2+S_**2)**0.5
        meas=(f"`energy_per_site` and `sigma_per_site` are the verifier's. `op_verify.py score` at {VER}, {sc[0]['n_samples']:,} samples per seed,\n"
              f"gave {runs}. `op_verify.py combine` of the two gave\n{E_:.6f} +- {S_:.1e}, `verified: {str(ent.get('verified')).lower()}`, "
              f"`new_record: {str(ent.get('new_record')).lower()}`. `samples` counts both runs. The verifier's error bar is the\n"
              f"largest of its three estimates (chain means, blocking, autocorrelation time).\n\n{stat}\n\n"
              f"For comparison, {nk} The two energies differ by {z:.1f} sigma, with both errors added in quadrature.")
    else:
        meas=f"`energy_per_site` and `sigma_per_site` are not the verifier's. {nk}"
        if sc: meas+=f"\n\n`op_verify.py score` at {VER} gave {runs}. {stat}"
    meas+="\n\nThe raw output of every run is in `log.txt`, together with the training log and the output of\n`op_verify.py logpsi-check`."
    readme=f'''# {e['system']} on {iid}

{e['what'].strip()}

It was trained with {e.get('solver', "NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form)")} on the verifier's own
Hamiltonian (`qrec_verify/hamiltonians.py` at {VER}): {e['train'].strip()}
Code and checkpoint: https://github.com/{GH} (Apache-2.0), with the training history and our verifier scores
under `results/{fid}/`.

## Measurement

{meas}

The energy to beat on this instance is {bar} per site.

## AI involvement

The agent in this repository chose the instance, wrote the state and the training code, ran the training on a
cloud GPU and measured the state with the verifier. I set the goal and the spending cap, and I approved the submission.
'''
    open(sd+"README.md","w").write(readme)
    log="# training log (python train.py, resumable; 'resumed' lines mark restarts of the low-priority node)\n"+blob["train.log"].decode()
    log+="\n# measurement by the training code after training (measure.json)\n"+json.dumps(m)+"\n"
    for s in sc: log+=f"\n# op_verify.py score, seed {s['seed']}: E/site {s['energy_per_site']:.8f} +- {s['sigma_per_site']:.1e}, status {s['status']}, qualified {s['qualified']}, {s['n_samples']} samples, {s['wall_s']/60:.1f} min\n"
    if ent: log+="\n# op_verify.py combine\n"+json.dumps({k:v for k,v in ent.items() if not isinstance(v,(list,dict))})+"\n"
    log+="\n# op_verify.py logpsi-check\n"+lp
    open(sd+"log.txt","w").write(log)
    print(run, iid, "E", m["energy_per_site"], "bar", bar, "scores", [(s["energy_per_site"],s["qualified"]) for s in sc], "entry", ent and {k:ent.get(k) for k in("verified","new_record","energy_per_site","sigma_per_site")}, "->", sd)

for r in sys.argv[1:]: main(r)

# VMC with stochastic reconfiguration (NetKet's VMC_SR, sample-space form) on the verifier's own Hamiltonian.
# Resumable: the run directory holds params.msgpack and history.json, and a restart continues from them.
# That matters on low-priority cloud nodes, which get evicted. With BLOB_SAS set, the run directory is
# synced to a blob container. At the end the state is measured with 65,536 samples (measure.json).
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--instance-file")
g.add_argument("--small", help="a small-system spec of the verifier's ed-gate")
ap.add_argument("--verifier", required=True)
ap.add_argument("--state", required=True, help="file.py:NAME")
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=800)
ap.add_argument("--samples", type=int, default=4096)
ap.add_argument("--chains", type=int, default=1024)
ap.add_argument("--discard", type=int, default=4)
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--lr-final", type=float, default=0.05, help="fraction of lr at the end (cosine)")
ap.add_argument("--shift0", type=float, default=1e-2)
ap.add_argument("--shift1", type=float, default=1e-4)
ap.add_argument("--chunk", type=int, default=None)
ap.add_argument("--chunk-bwd", type=int, default=None)
ap.add_argument("--dense-jacobian", action="store_true")
ap.add_argument("--lowmem", action="store_true", help="my own SR step with one real copy of the Jacobian (lowmem_sr.py)")
ap.add_argument("--col-block", type=int, default=16384)
ap.add_argument("--switch", type=int, default=0, help="from this step on use --samples2 samples")
ap.add_argument("--samples2", type=int, default=0)
ap.add_argument("--init", default=None)
ap.add_argument("--phase-iters", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save-every", type=int, default=25)
ap.add_argument("--final-samples", type=int, default=65536)
ap.add_argument("--deadline", type=float, default=0, help="unix time after which training stops and the state is measured")
a = ap.parse_args()

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import flax, optax
import netket as nk

sys.path.insert(0, str(Path(a.verifier).resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qrec_verify import hamiltonians as Hm, instance as I, score as SC
import blob, lowmem_sr

if a.small:
    inst, system = SC.small_system(a.small)
else:
    inst = json.load(open(a.instance_file))
    system = Hm.build(inst)
n = system.n_sites
div = I.per_site_divisor(inst)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
blob.pull(out)                                      # resume after an eviction

model = SC.build_model(a.state, inst)
if inst["model"] == "TFIsing":
    sampler = nk.sampler.MetropolisLocal(system.hilbert, n_chains=a.chains, sweep_size=n)
else:
    if inst["lattice"] in ("square", "triangular") and inst.get("boundary", "P") == "P":
        L = int(round(n ** 0.5))                    # the model's lattice must be the verifier's
        mine = (nk.graph.Triangular(extent=[L, L], pbc=True) if inst["lattice"] == "triangular"
                else nk.graph.Square(L, pbc=True))
        theirs = {tuple(sorted(e)) for e in system.graph.edges()}
        assert {tuple(sorted(e)) for e in mine.edges()} == theirs, "NetKet's bonds differ from the verifier's"
    sampler = nk.sampler.MetropolisExchange(system.hilbert, graph=SC.j1j2_exchange_graph(system), d_max=2,
                                            n_chains=a.chains, sweep_size=n)
vs = nk.vqs.MCState(sampler, model, n_samples=a.samples, n_discard_per_chain=a.discard, seed=a.seed,
                    chunk_size=a.chunk)
hist, done = [], {}
if (out / "params.msgpack").exists() and (out / "history.json").exists():
    vs.variables = flax.serialization.from_bytes(vs.variables, (out / "params.msgpack").read_bytes())
    hist = json.load(open(out / "history.json"))
    for h in hist:
        done[h["stage"]] = h["it"] + 1
    saved = json.load(open(out / "saved.json")) if (out / "saved.json").exists() else {}
    done = {k: min(v, saved.get(k, 0)) for k, v in done.items()}
    hist = [h for h in hist if h["it"] < done.get(h["stage"], 0)]
    print(f"resumed: {done}", flush=True)
elif a.init:
    vs.variables = flax.serialization.from_bytes(vs.variables, Path(a.init).read_bytes())
print(f"{inst['instance_id']}: N={n} parameters={vs.n_parameters} per-site divisor={div} "
      f"devices={jax.devices()}", flush=True)
t0 = time.time()


def save(state, tag, it):
    (out / "params.msgpack").write_bytes(flax.serialization.to_bytes(state.variables))
    json.dump(hist, open(out / "history.json", "w"))
    json.dump(dict(done, **{tag: it}), open(out / "saved.json", "w"))
    blob.push(out)


def run(state, iters, lr, shift, tag):
    start = done.get(tag, 0)
    if start >= iters:
        return
    opt = optax.sgd(lambda c: lr(c + start))
    driver = None if a.lowmem else nk.driver.VMC_SR(system.hamiltonian, opt, diag_shift=lambda c: shift(c + start),
                              variational_state=state, chunk_size_bwd=a.chunk_bwd,
                              on_the_fly=False if a.dense_jacobian else None)

    def callback(step, log, drv):
        it = start + step
        e = log["Energy"]
        hist.append({"stage": tag, "it": it, "E": float(e.mean.real) / div, "sigma": float(e.error_of_mean) / div,
                     "var": float(e.variance) / div ** 2, "rhat": float(e.R_hat),
                     "acc": float(state.sampler_state.acceptance), "t": time.time() - t0})
        if it % 10 == 0:
            h = hist[-1]
            print(f"{tag} it {it:5d}  E/site {h['E']:.6f} +- {h['sigma']:.1e}  var {h['var']:.2e}  "
                  f"rhat {h['rhat']:.3f}  acc {h['acc']:.2f}  {h['t']:.0f}s", flush=True)
        if not np.isfinite(hist[-1]["E"]):
            flag["bad"] = True
            return False
        if (it + 1) % a.save_every == 0:
            save(state, tag, it + 1)
        if a.deadline and time.time() > a.deadline:
            flag["end"] = it + 1
            return False
        return True

    flag = {}
    if a.lowmem:
        step = lowmem_sr.make_step(state, system.hamiltonian, chunk_bwd=a.chunk_bwd or 64, col_block=a.col_block)
        for k in range(iters - start):
            stats = step(float(lr(k + start)), float(shift(k + start)))
            if not callback(k, {"Energy": stats}, None):
                break
    else:
        driver.run(iters - start, callback=callback, show_progress=False)
    if flag.get("bad"):
        sys.exit("non-finite energy: stopped without saving (the last checkpoint is kept)")
    end = flag.get("end", iters)
    save(state, tag, end)
    done[tag] = end


if a.phase_iters:
    # train the phases first at equal amplitudes (Roth, Szabo and MacDonald, 2023)
    pm = SC.load_callable(a.state)(inst, equal_amplitudes=True)
    vp = nk.vqs.MCState(sampler, pm, n_samples=a.samples, n_discard_per_chain=a.discard, seed=a.seed,
                        chunk_size=a.chunk)
    vp.variables = vs.variables
    run(vp, a.phase_iters, lambda c: a.lr, lambda c: a.shift0, "phase")
    vs.variables = vp.variables

lr_full = optax.cosine_decay_schedule(a.lr, a.iters, alpha=a.lr_final)
shift_full = optax.exponential_decay(a.shift0, a.iters, a.shift1 / a.shift0)
if a.switch and a.samples2:
    # cheap steps first, more samples once the energy is near the noise floor
    run(vs, min(a.switch, a.iters), lr_full, shift_full, "full")
    vs.n_samples = a.samples2
run(vs, a.iters, lr_full, shift_full, "full")

vs.n_samples = a.final_samples
e = vs.expect(system.hamiltonian)
res = {"instance": inst["instance_id"], "energy_per_site": float(e.mean.real) / div,
       "sigma_per_site": float(e.error_of_mean) / div, "variance": float(e.variance) / div ** 2,
       "rhat": float(e.R_hat), "samples": int(vs.n_samples), "parameters": int(vs.n_parameters),
       "train_seconds": time.time() - t0}
json.dump(res, open(out / "measure.json", "w"), indent=1)
np.savez(out / "configs.npz", x=np.asarray(vs.samples).reshape(-1, n)[:64].astype(np.int8),
         logpsi=np.asarray(vs.log_value(vs.samples.reshape(-1, n)[:64])))
blob.push(out)
print(json.dumps(res), flush=True)

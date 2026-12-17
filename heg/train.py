# VMC with stochastic reconfiguration for nbf.py. The local energy uses the verifier's own
# Ewald sum and kinetic energy (qrec_verify/continuum.py), so training and scoring agree.
#   python train.py --instance-file I.json --verifier V --out run/ [--iters N]
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--instance-file", required=True)
ap.add_argument("--verifier", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--chains", type=int, default=1024)
ap.add_argument("--moves", type=int, default=10)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--diag", type=float, default=1e-3)
ap.add_argument("--trust", type=float, default=0.1)
ap.add_argument("--init", default=None)
ap.add_argument("--measure", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chunk", type=int, default=256)
a = ap.parse_args()

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import pickle

sys.path.insert(0, str(Path(a.verifier).resolve()))
from qrec_verify import continuum as CT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbf

inst = json.load(open(a.instance_file))
cell = CT.cell_from_instance(inst)
n, dim = cell.n, cell.dim
_, _, L, _, _ = nbf.geometry(inst)
assert np.allclose(cell.A, L * np.eye(dim)), (cell.A, L)
pe = CT.Ewald.build(cell.A).energy_fn(n)
apply_fn = nbf.build(inst)
params = nbf.init_params(inst, a.seed)
if a.init:
    params = pickle.load(open(a.init, "rb"))
flat0, unravel = ravel_pytree(params)
print(f"N={n} dim={dim} L={L:.4f} params={flat0.size}", flush=True)

def logabs1(p, x):
    return apply_fn(unravel(p), x[None])[1][0]

def eloc1(p, x):
    ke = CT.kinetic_fn(lambda y: logabs1(p, y).astype(jnp.complex128), n * dim)(x)
    return jnp.real(ke) + pe(x)

_eloc = jax.jit(jax.vmap(eloc1, in_axes=(None, 0)))
_grad = jax.jit(jax.vmap(jax.grad(logabs1), in_axes=(None, 0)))
def _chunked(f):
    # evaluate in chunks so the Laplacian of many walkers fits in GPU memory
    return lambda p, x: jnp.concatenate([f(p, x[i:i + a.chunk]) for i in range(0, x.shape[0], a.chunk)])
eloc = _chunked(_eloc); grad_logabs = _chunked(_grad)
logabs_b = jax.jit(jax.vmap(logabs1, in_axes=(None, 0)))

@jax.jit
def sweep(p, key, x, step):
    la = logabs_b(p, x)
    def body(c, k):
        x, la, acc = c
        k1, k2 = jax.random.split(k)
        xn = jnp.mod(x + step * jax.random.normal(k1, x.shape), L)
        lan = logabs_b(p, xn)
        ok = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lan - la)
        return (jnp.where(ok[:, None], xn, x), jnp.where(ok, lan, la), acc + jnp.mean(ok)), None
    (x, _, acc), _ = jax.lax.scan(body, (x, la, 0.0), jax.random.split(key, a.moves))
    return x, acc / a.moves

def blocking_error(e):
    e = np.asarray(e, float); best = e.std() / np.sqrt(len(e))
    while len(e) >= 32:
        e = 0.5 * (e[: len(e) // 2 * 2 : 2] + e[1 : len(e) // 2 * 2 : 2]); best = max(best, e.std() / np.sqrt(len(e)))
    return best

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
key = jax.random.PRNGKey(a.seed + 1)
key, k0 = jax.random.split(key)
x = jax.random.uniform(k0, (a.chains, n * dim)) * L
p = flat0; step = 0.3 * cell.rs
for _ in range(30):
    key, k = jax.random.split(key); x, acc = sweep(p, k, x, step); step *= float(np.clip(acc / 0.5, 0.7, 1.3))
hist = []; t0 = time.time()
for it in range(a.iters):
    key, k = jax.random.split(key)
    x, acc = sweep(p, k, x, step); step *= float(np.clip(acc / 0.5, 0.9, 1.1))
    e = eloc(p, x); O = grad_logabs(p, x); em = jnp.mean(e); Oc = O - O.mean(0)
    g = 2 * Oc.T @ (e - em) / e.shape[0]; S = Oc.T @ Oc / e.shape[0]
    S = S + a.diag * jnp.diag(jnp.diag(S)) + 1e-8 * jnp.eye(S.shape[0])
    dp = jnp.linalg.solve(S, g); norm = float(jnp.sqrt(dp @ S @ dp))
    lr = a.lr * min(1.0, a.trust / max(norm * a.lr, 1e-12)); p = p - lr * dp
    hist.append({"it": it, "E": float(em), "var": float(jnp.var(e)), "acc": float(acc)})
    if it % 10 == 0 or it == a.iters - 1:
        print(f"it {it:4d} E {float(em):.6f} var {float(jnp.var(e)):.5f} acc {float(acc):.2f} {time.time()-t0:.0f}s", flush=True)
        pickle.dump(unravel(p), open(out / "params.pkl", "wb"))
json.dump(hist, open(out / "history.json", "w"))
blocks = []
for b in range(a.measure):
    key, k = jax.random.split(key); x, acc = sweep(p, k, x, step); blocks.append(float(jnp.mean(eloc(p, x))))
res = {"energy_total": float(np.mean(blocks)), "sigma_total": blocking_error(blocks), "blocks": len(blocks), "chains": a.chains}
json.dump(res, open(out / "measure.json", "w"), indent=1); pickle.dump(unravel(p), open(out / "params.pkl", "wb"))
print(json.dumps(res), flush=True)

# Checks lowmem_sr.make_step against the update of nk.driver.VMC_SR on the same samples and parameters.
# python check_lowmem_sr.py VERIFIER_DIR INSTANCE_FILE states.py:NAME
import json, sys
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np, optax, netket as nk
from jax.flatten_util import ravel_pytree
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from qrec_verify import hamiltonians as Hm, score as SC
import lowmem_sr

inst = json.load(open(sys.argv[2]))
system = Hm.build(inst)
model = SC.build_model(sys.argv[3], inst)
sampler = nk.sampler.MetropolisExchange(system.hilbert, graph=SC.j1j2_exchange_graph(system), d_max=2,
                                        n_chains=32, sweep_size=system.n_sites)
vs = nk.vqs.MCState(sampler, model, n_samples=128, n_discard_per_chain=4, seed=1, chunk_size=4096)
lr, shift = 0.02, 1e-2
import netket._src.driver.vmc_sr as vmc_sr

drv = nk.driver.VMC_SR(system.hamiltonian, optax.sgd(lr), diag_shift=shift, variational_state=vs, on_the_fly=False)
p0 = vs.parameters
x = vs.samples.reshape(-1, system.n_sites)
eloc = vs.local_estimators(system.hamiltonian)
dp, _, _ = vmc_sr.srt(vs._apply_fun, eloc, p0, vs.model_state, x, diag_shift=shift, solver_fn=drv._linear_solver,
                      mode=drv.mode, chunk_size=32)
d_nk = -lr * ravel_pytree(dp)[0]
step = lowmem_sr.make_step(vs, system.hamiltonian, chunk_bwd=32, col_block=5000)
stats = step(lr, shift, resample=False)                # same samples: they are still cached
d_me = ravel_pytree(jax.tree_util.tree_map(lambda a, b: a - b, vs.parameters, p0))[0]
print("energy", stats)
print("norm netket", float(np.linalg.norm(d_nk)), "norm ours", float(np.linalg.norm(d_me)),
      "relative difference", float(np.linalg.norm(d_nk - d_me) / np.linalg.norm(d_nk)))

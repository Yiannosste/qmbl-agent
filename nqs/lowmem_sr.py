# Stochastic reconfiguration in its sample-space form, with one copy of the Jacobian on the GPU.
#
# Why: NetKet's VMC_SR needs 64 bytes per (sample, complex parameter) with a dense Jacobian, and its lazy mode
# does not chunk over samples. So a 6-layer GCNN on the 12 x 12 lattice (369,840 parameters, 2048 samples)
# does not fit on one 80 GB card. Here I write the Jacobian once, chunk by chunk, into a real buffer X of
# shape (2 Ns, 2 Np): 32 bytes per pair, half of NetKet's dense mode.
# Rows 0..Ns-1 hold d Re(log psi)/d r, rows Ns..2Ns-1 hold d Im(log psi)/d r, with r = (Re theta, Im theta).
# The centring is applied to the Gram matrix, never to X, and the Gram matrix is summed over column blocks,
# so nothing of the size of X is ever copied.
#
# With dO = O - <O> and eps = E_loc - <E>, the update is the one of SR for real parameters,
#   dr = Xc^T (Xc Xc^T + shift)^-1 y,   Xc = [Re dO; Im dO] / sqrt(Ns),   y = 2 [Re eps; Im eps] / sqrt(Ns),
# and r <- r - lr dr. It is the same step as nk.driver.VMC_SR (checked against it in check_lowmem_sr.py).
import jax
import jax.numpy as jnp
import netket as nk
from jax.flatten_util import ravel_pytree


def make_step(state, hamiltonian, chunk_bwd=64, col_block=16384):
    apply = state._apply_fun
    model_state = state.model_state
    split = lambda p: (jax.tree_util.tree_map(jnp.real, p), jax.tree_util.tree_map(jnp.imag, p))
    r0, unravel = ravel_pytree(split(state.parameters))
    P = r0.size

    def join(r):
        re, im = unravel(r)
        return jax.tree_util.tree_map(lambda a, b: a + 1j * b, re, im)

    def logpsi(r, x):
        out = apply({"params": join(r), **model_state}, x[None])[0]
        return jnp.stack([out.real, out.imag])

    @jax.jit
    def jac_chunk(r, xs):                               # (c, N) -> (2, c, P)
        return jnp.moveaxis(jax.vmap(jax.jacrev(logpsi), (None, 0))(r, xs), 1, 0)

    def _write(X, rows, i):
        return jax.lax.dynamic_update_slice(X, rows, (i, 0))

    write = jax.jit(_write, donate_argnums=0)

    @jax.jit
    def gram_block(X, s):
        b = jax.lax.dynamic_slice(X, (0, s), (X.shape[0], col_block))
        return b @ b.T

    tail = (P // col_block) * col_block                 # the last, shorter block starts here

    @jax.jit
    def gram_tail(X):
        b = X[:, tail:]
        return b @ b.T

    @jax.jit
    def solve(T, eloc, shift):
        ns = eloc.size

        def centre(m):                                  # subtract the mean over the samples in each half
            m3 = m.reshape(2, ns, -1)
            return (m3 - m3.mean(axis=1, keepdims=True)).reshape(m.shape)

        G = centre(centre(T).T).T / ns                  # Hb T Hb / Ns, Hb = centring of each half
        eps = eloc - eloc.mean()
        y = 2 * jnp.concatenate([eps.real, eps.imag]) / jnp.sqrt(ns)   # the factor 2 is NetKet's convention
        v = jax.scipy.linalg.solve(G + shift * jnp.eye(2 * ns), y, assume_a="pos")
        return centre(v[:, None])[:, 0] / jnp.sqrt(ns)

    @jax.jit
    def update(r, w, X, lr):
        return r - lr * (w @ X)

    def step(lr, shift, resample=True):
        if resample:
            state.reset()
        x = state.samples.reshape(-1, state.samples.shape[-1])
        eloc = state.local_estimators(hamiltonian)      # (chains, per chain), same order as the samples
        stats = nk.stats.statistics(eloc)
        eloc = eloc.reshape(-1)
        ns = x.shape[0]
        r, _ = ravel_pytree(split(state.parameters))
        X = jnp.zeros((2 * ns, P))
        for i in range(0, ns, chunk_bwd):
            j = jac_chunk(r, x[i:i + chunk_bwd])
            X = write(X, j[0], i)
            X = write(X, j[1], ns + i)
        T = jnp.zeros((2 * ns, 2 * ns))
        for s in range(0, tail, col_block):
            T = T + gram_block(X, s)
        if tail < P:
            T = T + gram_tail(X)
        w = solve(T, eloc, shift)
        r = update(r, w, X, lr)
        del X, T
        state.parameters = join(r)
        return stats

    return step

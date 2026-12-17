# Neural Slater-Jastrow-backflow state for QMBL's electron gas (HEG2D square, HEG3D sc), Gamma twist.
#
# Contract (verifier, `--state jax:nbf.py:build`): build(instance) returns apply_fn(params, x),
# x float64 (batch, N*dim), positions in bohr, spin-up electrons first; returns (sign, log|psi|).
#
# psi = exp(J) det[phi_k(y_i)]_up det[phi_k(y_i)]_dn
#   s_ij = (L / 2pi) sin(2pi d_ij / L)     smooth periodic displacement, equal to d_ij near 0
#   rt_ij = |(L / pi) sin(pi d_ij / L)|    smooth periodic distance, equal to r_ij near 0
#   y_i  = r_i + sum_j eta(f_ij) s_ij      backflow, eta a small MLP of pair features f_ij
#   J    = sum_{i<j} [ c_s rt / (1 + rt / F_s) + rt^2 g(f_ij) ]   cusp term + MLP correction
# Everything is a smooth function of the positions on the torus, so psi is periodic, smooth away
# from coincidences and antisymmetric within a spin.

import numpy as np
import jax
import jax.numpy as jnp

HID = 16


def geometry(inst):
    p = inst["params"]
    n_up, n_dn, rs = int(p["N_up"]), int(p["N_dn"]), float(p["rs"])
    dim = 2 if inst["model"] == "HEG2D" else 3
    if (dim == 2 and inst["lattice"] != "square") or (dim == 3 and inst["lattice"] != "sc"):
        raise ValueError("square (2D) or sc (3D) cells only")
    n = n_up + n_dn
    L = np.sqrt(n * np.pi) * rs if dim == 2 else (4 * np.pi * n / 3) ** (1 / 3) * rs
    return n_up, n_dn, L, dim, rs


def _kset(ns, L, dim):
    r = range(-8, 9)
    m = np.array(np.meshgrid(*[r] * dim, indexing="ij")).reshape(dim, -1).T
    e = np.sum(m ** 2, 1)
    order = np.lexsort(tuple(m[:, i] for i in reversed(range(dim))) + (e,))
    m, e = m[order], e[order]
    if ns and e[ns] == e[ns - 1]:
        raise ValueError(f"{ns} electrons do not fill a closed shell")
    occ = m[:ns]
    def pos(v):
        for c in v:
            if c != 0:
                return c > 0
        return False
    half = np.array([v for v in occ if pos(v)], float).reshape(-1, dim)
    assert 1 + 2 * len(half) == ns or (ns == 0)
    return half * (2 * np.pi / L)


def _mlp_init(key, sizes, scale_last=1e-2):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (a, b)) / np.sqrt(a)
        if i == len(sizes) - 2:
            w = w * scale_last
        ps.append((w, jnp.zeros(b)))
    return ps


def _mlp(ps, h):
    if isinstance(ps, dict):                              # layout read back from .npz: {"0": {"0": w, "1": b}, ...}
        ps = [(ps[k]["0"], ps[k]["1"]) for k in sorted(ps, key=int)]
    for w, b in ps[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = ps[-1]
    return h @ w + b


def init_params(inst, seed=0):
    n_up, n_dn, L, dim, rs = geometry(inst)
    nf = 1 + dim + 1
    k = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(k)
    f0 = 1.5 * np.sqrt(rs) if dim == 2 else 1.2 * np.sqrt(rs)
    return {
        "logF": jnp.log(jnp.array([f0, 1.6 * f0])),        # anti, parallel
        "eta": _mlp_init(k1, [nf, HID, HID, 1]),
        "g": _mlp_init(k2, [nf, HID, HID, 1]),
        "bf_scale": jnp.array(0.0),
    }


def build(inst):
    n_up, n_dn, L, dim, rs = geometry(inst)
    n = n_up + n_dn
    ku, kd = _kset(n_up, L, dim), _kset(n_dn, L, dim)
    spin = np.array([0] * n_up + [1] * n_dn)
    same = (spin[:, None] == spin[None, :]).astype(float)
    cusp = np.where(same > 0, 1.0 / (dim + 1) if dim == 2 else 0.25, 1.0 / (dim - 1) if dim == 2 else 0.5)
    # 2D: 1 (anti), 1/3 (par); 3D: 1/2 (anti), 1/4 (par)
    if dim == 2:
        cusp = np.where(same > 0, 1.0 / 3.0, 1.0)
    off = 1.0 - np.eye(n)
    iu = np.triu_indices(n, 1)
    same_j, cusp_j, off_j = jnp.array(same), jnp.array(cusp), jnp.array(off)

    def orbitals(y, ks):
        ph = y @ ks.T                                     # (ne, nk)
        cols = [jnp.ones((y.shape[0], 1))]
        if ks.shape[0]:
            cols += [jnp.cos(ph), jnp.sin(ph)]
        return jnp.concatenate(cols, 1)

    def single(p, x):
        r = x.reshape(n, dim)
        d = r[:, None, :] - r[None, :, :]                 # (n, n, dim)
        s = (L / (2 * np.pi)) * jnp.sin(2 * np.pi * d / L)
        q = (L / np.pi) * jnp.sin(np.pi * d / L)
        rt2 = jnp.sum(q ** 2, -1) + jnp.eye(n)            # avoid sqrt(0) on the diagonal
        rt = jnp.sqrt(rt2) * off_j
        feat = jnp.concatenate([rt[..., None] / L, jnp.cos(2 * np.pi * d / L), same_j[..., None]], -1)
        eta = _mlp(p["eta"], feat)[..., 0] * off_j
        y = r + p["bf_scale"] * 0 + jnp.einsum("ij,ijd->id", eta, s)
        F = jnp.exp(p["logF"])
        Fm = jnp.where(same_j > 0, F[1], F[0])
        u = cusp_j * rt / (1 + rt / Fm) + (rt ** 2 / L ** 2) * _mlp(p["g"], feat)[..., 0]
        J = 0.5 * jnp.sum(u * off_j)
        su, lu = jnp.linalg.slogdet(orbitals(y[:n_up], ku))
        if n_dn:
            sd, ld = jnp.linalg.slogdet(orbitals(y[n_up:], kd))
        else:
            sd, ld = 1.0, 0.0
        return su * sd, lu + ld + J

    def apply_fn(params, x):
        return jax.vmap(single, in_axes=(None, 0))(params, x)

    return apply_fn

# Variational states for QMBL: Open Problems, in the verifier's flax contract:
# NAME(instance) returns a flax module that maps x (int8, entries +-1, shape (batch, N)) to log psi (complex128).
# Every state is a group-convolutional network times a fixed phase prefactor. The prefactor holds the sign
# structure of the nearby ordered phase, so the network only learns the deviation from it.
import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np


def _square_side(instance):
    L = int(round(int(instance["n_sites"]) ** 0.5))
    if L * L != int(instance["n_sites"]) or instance["lattice"] != "square" or instance.get("boundary", "P") != "P":
        raise ValueError("written for the periodic L x L square lattice")
    return L


class SignGCNN(nn.Module):
    """log psi(x) = GCNN(x) + i pi N_up(S): a fixed sign rule times a group-convolutional network in the
    trivial representation of the lattice's space group. S is the set of sites of the rule: the checkerboard
    sublattice (Marshall, Neel side) or every second row (stripe side)."""
    L: int
    layers: int
    features: int
    rule: str = "marshall"
    equal_amplitudes: bool = False

    def setup(self):
        graph = nk.graph.Square(self.L, pbc=True)
        xy = np.rint(graph.positions).astype(int)
        if self.rule == "marshall":
            sel = xy.sum(axis=1) % 2 == 0
            sym = graph
        elif self.rule == "stripe":                     # rows of constant x alternate; breaks C4, keeps D2
            sel = xy[:, 0] % 2 == 0
            sym = nk.graph.Lattice(basis_vectors=graph.basis_vectors, extent=graph.extent, pbc=True,
                                   point_group=nk.utils.group.planar.rectangle())
        else:
            raise ValueError(self.rule)
        self.sel = tuple(bool(v) for v in sel)
        self.net = nk.models.GCNN(symmetries=sym, layers=self.layers, features=self.features, mode="fft",
                                  complex_output=True, param_dtype=complex,
                                  equal_amplitudes=self.equal_amplitudes)

    def __call__(self, x):
        n_up = jnp.sum(jnp.where(jnp.asarray(self.sel), (1 + x) // 2, 0), axis=-1)
        return self.net(x) + 1j * jnp.pi * n_up


def sq_l4f8(instance, equal_amplitudes=False):
    return SignGCNN(L=_square_side(instance), layers=4, features=8, equal_amplitudes=equal_amplitudes)


def sq_l6f8(instance, equal_amplitudes=False):
    return SignGCNN(L=_square_side(instance), layers=6, features=8, equal_amplitudes=equal_amplitudes)


def sq_l8f8(instance, equal_amplitudes=False):
    return SignGCNN(L=_square_side(instance), layers=8, features=8, equal_amplitudes=equal_amplitudes)


def sq_stripe_l4f8(instance, equal_amplitudes=False):
    return SignGCNN(L=_square_side(instance), layers=4, features=8, rule="stripe",
                    equal_amplitudes=equal_amplitudes)


def sq_stripe_l6f8(instance, equal_amplitudes=False):
    return SignGCNN(L=_square_side(instance), layers=6, features=8, rule="stripe",
                    equal_amplitudes=equal_amplitudes)


class PositiveGCNN(nn.Module):
    """Transverse-field Ising model in the verifier's sign convention (stoquastic): a real GCNN gives
    log|psi|, and psi(x) = phi(x) + phi(-x) puts the state in the even sector of the global spin flip."""
    L: int
    layers: int
    features: int

    def setup(self):
        graph = nk.graph.Square(self.L, pbc=True)
        self.net = nk.models.GCNN(symmetries=graph, layers=self.layers, features=self.features, mode="fft",
                                  complex_output=False, param_dtype=float)

    def __call__(self, x):
        a = self.net(x)
        b = self.net(-x)
        return jnp.logaddexp(a, b).astype(complex)


def tfim_l4f8(instance):
    return PositiveGCNN(L=_square_side(instance), layers=4, features=8)


def tfim_l6f8(instance):
    return PositiveGCNN(L=_square_side(instance), layers=6, features=8)


def _tri_lattice(L, point_group):
    t = nk.graph.Triangular(extent=[L, L], pbc=True)
    if point_group is None:
        return t, t
    return t, nk.graph.Lattice(basis_vectors=t.basis_vectors, extent=t.extent, pbc=True, point_group=point_group)


class Tri120GCNN(nn.Module):
    """Triangular lattice. log psi(x) = GCNN(x) + i (2 pi / 3) sum_{i up} c_i, with c_i = 0, 1, 2 the
    three-sublattice colour of site i: the phases of the classical 120-degree state with the ordering plane
    perpendicular to the quantisation axis. Translations change the prefactor by a global phase only when
    N_up is a multiple of 3; the network is symmetric under translations and the C3 rotations about a site,
    which keep the colours."""
    L: int
    layers: int
    features: int
    equal_amplitudes: bool = False

    def setup(self):
        if self.L % 3 or (self.L * self.L // 2) % 3:
            raise ValueError("needs L and N/2 to be multiples of 3")
        tri, sym = _tri_lattice(self.L, nk.utils.group.planar.C(3))
        # integer coordinates (a, b) of site i = a L + b; colour = (a - b) mod 3 is a proper 3-colouring
        # of the triangular lattice with bonds along a1, a2 and a2 - a1 or a1 + a2 (checked in train.py).
        idx = np.arange(self.L * self.L)
        a, b = idx // self.L, idx % self.L
        col = colour_triangular(tri, a, b)
        self.col = tuple(int(c) for c in col)
        self.net = nk.models.GCNN(symmetries=sym, layers=self.layers, features=self.features, mode="fft",
                                  complex_output=True, param_dtype=complex,
                                  equal_amplitudes=self.equal_amplitudes)

    def __call__(self, x):
        k = jnp.sum(jnp.asarray(self.col) * ((1 + x) // 2), axis=-1)
        return self.net(x) + 1j * (2 * jnp.pi / 3) * k


def colour_triangular(tri, a, b):
    edges = np.array(tri.edges())
    for s in (1, -1):
        col = (a + s * b) % 3
        if np.all(col[edges[:, 0]] != col[edges[:, 1]]):
            return col
    raise ValueError("no linear 3-colouring of this triangular cluster")


def tri120_l4f8(instance, equal_amplitudes=False):
    L = int(round(int(instance["n_sites"]) ** 0.5))
    return Tri120GCNN(L=L, layers=4, features=8, equal_amplitudes=equal_amplitudes)


def tri120_l6f8(instance, equal_amplitudes=False):
    L = int(round(int(instance["n_sites"]) ** 0.5))
    return Tri120GCNN(L=L, layers=6, features=8, equal_amplitudes=equal_amplitudes)


def shastry_edges(L):
    """Bonds of the Shastry-Sutherland model on the periodic L x L square, sites i = x L + y, in the verifier's
    convention: nearest neighbours (colour 0) and the dimers (colour 1): the diagonal (x, y)-(x+1, y+1) on the
    plaquettes with x and y even, the anti-diagonal (x+1, y)-(x, y+1) on those with x and y odd."""
    s = lambda x, y: (x % L) * L + (y % L)
    nn, dim = set(), set()
    for x in range(L):
        for y in range(L):
            nn.add(tuple(sorted((s(x, y), s(x + 1, y)))))
            nn.add(tuple(sorted((s(x, y), s(x, y + 1)))))
            if x % 2 == 0 and y % 2 == 0:
                dim.add(tuple(sorted((s(x, y), s(x + 1, y + 1)))))
            if x % 2 == 1 and y % 2 == 1:
                dim.add(tuple(sorted((s(x + 1, y), s(x, y + 1)))))
    return sorted(nn), sorted(dim)


class ShastryGCNN(nn.Module):
    """Shastry-Sutherland lattice. log psi(x) = GCNN(x) + i pi N_up(A): the Marshall sign of the square
    lattice (A: x + y even) times a group-convolutional network, symmetric under every permutation of the
    sites that maps square bonds to square bonds and dimers to dimers (the space group p4g of the lattice:
    2 L^2 elements on the L x L torus for L > 4)."""
    L: int
    layers: int
    features: int
    marshall: bool = True
    equal_amplitudes: bool = False

    def setup(self):
        nn_b, dim_b = shastry_edges(self.L)
        g = nk.graph.Graph(edges=[(i, j, 0) for i, j in nn_b] + [(i, j, 1) for i, j in dim_b])
        idx = np.arange(self.L * self.L)
        self.sub_a = tuple(bool(v) for v in ((idx // self.L + idx % self.L) % 2 == 0))
        self.net = nk.models.GCNN(symmetries=g.automorphisms(), layers=self.layers, features=self.features,
                                  complex_output=True, param_dtype=complex,
                                  equal_amplitudes=self.equal_amplitudes)

    def __call__(self, x):
        out = self.net(x)
        if self.marshall:
            out = out + 1j * jnp.pi * jnp.sum(jnp.where(jnp.asarray(self.sub_a), (1 + x) // 2, 0), axis=-1)
        return out


def _ss_side(instance):
    L = int(round(int(instance["n_sites"]) ** 0.5))
    if instance["model"] != "ShastrySutherland" or instance.get("boundary", "P") != "P":
        raise ValueError("written for the periodic Shastry-Sutherland lattice")
    return L


def ss_l4f8(instance, equal_amplitudes=False):
    return ShastryGCNN(L=_ss_side(instance), layers=4, features=8, equal_amplitudes=equal_amplitudes)


def ss_l6f8(instance, equal_amplitudes=False):
    return ShastryGCNN(L=_ss_side(instance), layers=6, features=8, equal_amplitudes=equal_amplitudes)


def ss_nosign_l4f8(instance, equal_amplitudes=False):
    return ShastryGCNN(L=_ss_side(instance), layers=4, features=8, marshall=False,
                       equal_amplitudes=equal_amplitudes)


class HoneycombGCNN(nn.Module):
    """Honeycomb lattice, L x L two-site cells on the rhombic torus, sites in NetKet's order (the verifier's).
    log psi(x) = GCNN(x) + i pi N_up(A), A one of the two sublattices: the Marshall sign of the bipartite
    Heisenberg model times a network in the trivial representation of the space group (L^2 translations
    times C6v). For N/2 odd the product is odd under the operations that swap the sublattices, as the
    Marshall ground state is."""
    L: int
    layers: int
    features: int
    equal_amplitudes: bool = False

    def setup(self):
        g = nk.graph.Honeycomb(extent=[self.L, self.L], pbc=True)
        col = np.full(g.n_nodes, -1)
        col[0] = 0
        adj = g.adjacency_list()
        stack = [0]
        while stack:                                   # two-colouring by breadth-first search
            i = stack.pop()
            for j in adj[i]:
                if col[j] < 0:
                    col[j] = 1 - col[i]
                    stack.append(j)
                elif col[j] == col[i]:
                    raise ValueError("not bipartite")
        self.sub_a = tuple(bool(c == 0) for c in col)
        self.net = nk.models.GCNN(symmetries=g, layers=self.layers, features=self.features, mode="fft",
                                  complex_output=True, param_dtype=complex,
                                  equal_amplitudes=self.equal_amplitudes)

    def __call__(self, x):
        n_up = jnp.sum(jnp.where(jnp.asarray(self.sub_a), (1 + x) // 2, 0), axis=-1)
        return self.net(x) + 1j * jnp.pi * n_up


def _hc_side(instance):
    lat = instance["lattice"]
    if not lat.startswith("honeycomb-") or instance.get("boundary", "P") != "P":
        raise ValueError("written for the periodic honeycomb-LxL cluster")
    a, b = (int(v) for v in lat.split("-")[1].split("x"))
    if a != b or 2 * a * b != int(instance["n_sites"]):
        raise ValueError(lat)
    return a


def hc_l4f8(instance, equal_amplitudes=False):
    return HoneycombGCNN(L=_hc_side(instance), layers=4, features=8, equal_amplitudes=equal_amplitudes)


def hc_l6f8(instance, equal_amplitudes=False):
    return HoneycombGCNN(L=_hc_side(instance), layers=6, features=8, equal_amplitudes=equal_amplitudes)

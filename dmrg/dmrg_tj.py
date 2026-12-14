"""U(1)xU(1) DMRG (block2, SZ mode, 3-state t-J sites) for a QMBL tJ instance; bonds from the verifier's lists.
usage: python dmrg_tj.py INSTANCE.json OUTDIR D1,D2,... [--sweeps n] [--order snake|plain|file.json]"""
import sys, json, time, argparse, os
import numpy as np, h5py
VERIFIER = os.environ.get("VERIFIER", "verifier")          # a clone of the leaderboard's verifier
sys.path.insert(0, VERIFIER); sys.path.insert(0, os.path.join(VERIFIER, "adapters"))
from qrec_verify import mps as VM, tj
from mps_numpy import snake_order
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools

ap = argparse.ArgumentParser()
ap.add_argument("inst"); ap.add_argument("out"); ap.add_argument("Ds")
ap.add_argument("--sweeps", type=int, default=6)
ap.add_argument("--first-sweeps", type=int, default=12)
ap.add_argument("--order", default="snake")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--mem", type=float, default=6.0)
ap.add_argument("--noexport", default="")
a = ap.parse_args()
inst = json.load(open(a.inst)); os.makedirs(a.out, exist_ok=True)
basis, onsite, pairs = VM.hamiltonian_terms(inst)
assert basis == "electron" and not onsite
p = tj.params(inst); N = inst["n_sites"]
cl = tj.cluster(inst)
if a.order == "snake":
    import re
    m = re.fullmatch(r"rectangular-(\d+)x(\d+)", inst["lattice"])
    lx, ly = (int(m.group(1)), int(m.group(2))) if m else (int(round(N ** .5)),) * 2
    if lx <= ly:      # snake across the short axis x: position k runs y slow, x fast
        order = [x * ly + y for y in range(ly) for x in (range(lx) if y % 2 == 0 else range(lx - 1, -1, -1))]
    else:
        order = snake_order(lx, ly)
elif a.order == "plain":
    order = list(range(N))
else:
    order = json.load(open(a.order))
assert sorted(order) == list(range(N))
pos = {s: k for k, s in enumerate(order)}
scratch = os.path.abspath(a.out) + "/scratch"
driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SZ, n_threads=a.threads, stack_mem=int(a.mem * 2**30))
driver.initialize_system(n_sites=N, n_elec=p["n_up"] + p["n_dn"], spin=p["n_up"] - p["n_dn"])
Q = driver.bw.SX
site_basis = [[(Q(0, 0, 0), 1), (Q(1, 1, 0), 1), (Q(1, -1, 0), 1)]] * N
def E(r, c):
    m = np.zeros((3, 3)); m[r, c] = 1; return m
site_ops = [{"": np.eye(3), "c": E(1, 0), "d": E(0, 1), "C": E(2, 0), "D": E(0, 2)}] * N
driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
b = driver.expr_builder()
for i, j, kind, c in pairs:
    i, j = pos[i], pos[j]
    if kind == "tjhop":            # c * sum_s (c+_i c_j + h.c.), projected by the 3-state site
        b.add_term("cd", [i, j, j, i], c); b.add_term("CD", [i, j, j, i], c)
    elif kind == "tjJ":            # c * (S.S - n n / 4) = c/2 (S+S- + S-S+) - c/2 (n_up n_dn + n_dn n_up)
        b.add_term("cDCd", [i, i, j, j], 0.5 * c); b.add_term("CdcD", [i, i, j, j], 0.5 * c)
        b.add_term("cdCD", [i, i, j, j], -0.5 * c); b.add_term("CDcd", [i, i, j, j], -0.5 * c)
    else:
        raise ValueError(kind)
mpo = driver.get_mpo(b.finalize(adjust_order=True, fermionic_ops="cdCD"), iprint=0)
t0 = time.time()
PH = {(0, 0): 0, (1, 1): 1, (1, -1): 2}

def export(ket, D, etot):
    kc = driver.copy_mps(ket, tag="EXPC"); z = driver.adjust_mps(kc, dot=1)[0]
    m = MPSTools.from_block2(z)
    key = lambda q: (int(q.n), int(q.twos))
    tgt = (p["n_up"] + p["n_dn"], p["n_up"] - p["n_dn"])
    dims = [dict() for _ in range(N + 1)]; dims[0][(0, 0)] = 1; dims[N][tgt] = 1
    T = []
    for k in range(N):
        blocks = []
        for blk in m.tensors[k].blocks:
            q = blk.q_labels; r = np.asarray(blk.reduced)
            if k == 0:
                ql, qp, qr = (0, 0), key(q[0]), key(q[1]); r = r.reshape(1, r.shape[-1])
            elif k == N - 1:
                ql, qp, qr = key(q[0]), key(q[1]), tgt; r = r.reshape(r.shape[0], 1)
            else:
                ql, qp, qr = key(q[0]), key(q[1]), key(q[2]); r = r.reshape(r.shape[0], r.shape[-1])
            assert (ql[0] + qp[0], ql[1] + qp[1]) == qr, (k, ql, qp, qr)
            for bd, qq, d in ((k, ql, r.shape[0]), (k + 1, qr, r.shape[1])):
                assert dims[bd].setdefault(qq, d) == d
            blocks.append((ql, qp, qr, r))
        T.append(blocks)
    offs = []
    for d in dims:
        o, c = {}, 0
        for q in sorted(d):
            o[q] = c; c += d[q]
        offs.append((o, c))
    path = f"{a.out}/state_D{D}.h5"
    with h5py.File(path + ".tmp", "w") as f:
        f.attrs["format"] = "qmbl-mps"; f.attrs["format_version"] = 1
        f.attrs["local_basis"] = "electron"; f.attrs["n_sites"] = N
        f.attrs["instance_id"] = inst["instance_id"]; f.attrs["energy"] = float(etot)
        f.attrs["producer"] = f"block2 U(1)xU(1) DMRG, 3-state t-J sites, D={D}"
        f.create_dataset("site_order", data=np.asarray(order, dtype=np.int64))
        g = f.create_group("tensors")
        for k in range(N):
            A = np.zeros((offs[k][1], 4, offs[k + 1][1]))
            for ql, qp, qr, r in T[k]:
                A[offs[k][0][ql]:offs[k][0][ql] + r.shape[0], PH[qp], offs[k + 1][0][qr]:offs[k + 1][0][qr] + r.shape[1]] = r
            g.create_dataset(str(k), data=A, compression="gzip", compression_opts=1)
    os.replace(path + ".tmp", path)
    return max(c for _, c in offs)

ket = None
for n, D in enumerate(int(x) for x in a.Ds.split(",")):
    first = ket is None
    if first:
        ket = driver.get_random_mps(tag="KET", bond_dim=D, nroots=1)
    ns = a.first_sweeps if first else a.sweeps
    noises = [1e-3] * (ns - 8) + [1e-4] * 3 + [1e-5] * 2 + [0] * 3 if first else [1e-5] * (ns - 3) + [0] * 3
    thr = [1e-6] * (ns - 3) + [1e-8] * 3
    e = driver.dmrg(mpo, ket, n_sweeps=ns, bond_dims=[D] * ns, noises=noises, thrds=thr, iprint=1, tol=1e-9)
    kc = driver.copy_mps(ket, tag="EVC"); kc = driver.adjust_mps(kc, dot=1)[0]
    ee = driver.expectation(kc, mpo, kc) / driver.expectation(kc, driver.get_identity_mpo(), kc)
    print(f"RESULT D {D} E/N dmrg {e/N:.10f} stored {ee/N:.10f} E_tot {ee:.10f} t {time.time()-t0:.0f}s", flush=True)
    if str(D) not in a.noexport.split(","):
        chi = export(ket, D, ee)
        print(f"EXPORT D {D} dense chi {chi} file {os.path.getsize(f'{a.out}/state_D{D}.h5')/1e6:.1f} MB t {time.time()-t0:.0f}s", flush=True)

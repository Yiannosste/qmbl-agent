"""SU(2) DMRG (block2) for a QMBL Heisenberg / J1-J2 instance; bonds from the verifier's own lists.
usage: python dmrg_b2.py INSTANCE.json OUTDIR D1,D2,... [--sweeps n] [--order snake|plain|file.json] [--threads 4]
After each bond dimension D (SU(2) multiplets) it converts the state to the Sz basis and writes
OUTDIR/state_D{D}.h5 in the qmbl-mps format (dense tensors, gzip-compressed HDF5)."""
import sys, json, time, argparse, os
import numpy as np, h5py
VERIFIER = os.environ.get("VERIFIER", "verifier")          # a clone of the leaderboard's verifier
sys.path.insert(0, VERIFIER); sys.path.insert(0, os.path.join(VERIFIER, "adapters"))
from qrec_verify import mps as VM
from mps_numpy import snake_order
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
import block2

ap = argparse.ArgumentParser()
ap.add_argument("inst"); ap.add_argument("out"); ap.add_argument("Ds")
ap.add_argument("--sweeps", type=int, default=6)
ap.add_argument("--first-sweeps", type=int, default=10)
ap.add_argument("--order", default="snake")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--mem", type=float, default=6.0)
ap.add_argument("--restart", action="store_true")
ap.add_argument("--f32", action="store_true")
ap.add_argument("--noexport", default="")
a = ap.parse_args()
inst = json.load(open(a.inst)); os.makedirs(a.out, exist_ok=True)
basis, onsite, pairs = VM.hamiltonian_terms(inst)
assert basis == "spin-half" and not onsite
N = inst["n_sites"]
if a.order == "snake":
    L = int(round(N ** 0.5)); order = snake_order(L, L)
elif a.order == "plain":
    order = list(range(N))
else:
    order = json.load(open(a.order))
pos = {s: k for k, s in enumerate(order)}
scratch = os.path.abspath(a.out) + "/scratch"
driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2, n_threads=a.threads,
                    stack_mem=int(a.mem * 2**30))
driver.initialize_system(n_sites=N, heis_twos=1, spin=0)
b = driver.expr_builder()
for i, j, kind, c in pairs:                      # c * (Pauli s_i.s_j)/4 = c * S_i.S_j = -sqrt(3)/2 c (T+T)0
    assert kind == "heis"
    b.add_term("(T+T)0", sorted([pos[i], pos[j]]), -np.sqrt(3) / 2 * c)
mpo = driver.get_mpo(b.finalize(adjust_order=False), iprint=0)
t0 = time.time()

def export(ket, D, e_ss):
    kc = driver.copy_mps(ket, tag="EXPC")
    z = driver.mps_change_to_sz(kc, "EXPZ")
    z = driver.adjust_mps(z, dot=1)[0]
    m = MPSTools.from_block2(z)
    # bond bases: bond k sits left of site k; labels are (2*Sz) of the block to the left
    def tz(q): return int(q.twos)
    dims = [dict() for _ in range(N + 1)]
    dims[0][0] = 1; dims[N][0] = 1
    T = []
    for k in range(N):
        blocks = []
        for blk in m.tensors[k].blocks:
            q = blk.q_labels; r = np.asarray(blk.reduced)
            if k == 0:
                ql, qp, qr = 0, tz(q[0]), tz(q[1]); r = r.reshape(1, r.shape[-1])
            elif k == N - 1:
                ql, qp, qr = tz(q[0]), tz(q[1]), 0; r = r.reshape(r.shape[0], 1)
            else:
                ql, qp, qr = tz(q[0]), tz(q[1]), tz(q[2]); r = r.reshape(r.shape[0], r.shape[-1])
            if k == N - 1:
                assert ql + qp == 0, (ql, qp)
            else:
                assert ql + qp == qr, (ql, qp, qr)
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
    chi = max(c for _, c in offs)
    with h5py.File(path + ".tmp", "w") as f:
        f.attrs["format"] = "qmbl-mps"; f.attrs["format_version"] = 1
        f.attrs["local_basis"] = "spin-half"; f.attrs["n_sites"] = N
        f.attrs["instance_id"] = inst["instance_id"]; f.attrs["energy"] = float(4 * e_ss)
        f.attrs["producer"] = f"block2 {block2.__version__ if hasattr(block2,'__version__') else ''} SU(2) DMRG, D={D} multiplets, converted to Sz basis"
        f.create_dataset("site_order", data=np.asarray(order, dtype=np.int64))
        g = f.create_group("tensors")
        for k in range(N):
            A = np.zeros((offs[k][1], 2, offs[k + 1][1]), dtype=np.float32 if a.f32 else np.float64)
            for ql, qp, qr, r in T[k]:
                p = 0 if qp == 1 else 1
                A[offs[k][0][ql]:offs[k][0][ql] + r.shape[0], p, offs[k + 1][0][qr]:offs[k + 1][0][qr] + r.shape[1]] = r
            g.create_dataset(str(k), data=A, compression="gzip", compression_opts=1)
    os.replace(path + ".tmp", path)
    return chi

ket = None
if a.restart:
    ket = driver.load_mps(tag="KET")
for n, D in enumerate(int(x) for x in a.Ds.split(",")):
    first = ket is None
    if first:
        ket = driver.get_random_mps(tag="KET", bond_dim=D, nroots=1)
    ns = a.first_sweeps if first else a.sweeps
    noises = [1e-4] * (ns - 6) + [1e-5] * 3 + [0] * 3 if first else [1e-5] * (ns - 3) + [0] * 3
    thr = [1e-6] * (ns - 3) + [1e-8] * 3
    e = driver.dmrg(mpo, ket, n_sweeps=ns, bond_dims=[D] * ns, noises=noises, thrds=thr, iprint=1, tol=1e-9)
    # exact energy of the stored (truncated) MPS, not the last two-site energy
    kc = driver.copy_mps(ket, tag="EVC"); kc = driver.adjust_mps(kc, dot=1)[0]
    ee = driver.expectation(kc, mpo, kc) / driver.expectation(kc, driver.get_identity_mpo(), kc)
    print(f"RESULT D {D} E_SS/N dmrg {e/N:.10f} stored {ee/N:.10f} E_pauli {4*ee:.10f} t {time.time()-t0:.0f}s", flush=True)
    if str(D) not in a.noexport.split(","):
        chi = export(ket, D, ee)
        print(f"EXPORT D {D} dense chi {chi} file {os.path.getsize(f'{a.out}/state_D{D}.h5')/1e6:.1f} MB t {time.time()-t0:.0f}s", flush=True)

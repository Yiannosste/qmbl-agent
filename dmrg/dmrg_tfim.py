"""Z2-symmetric DMRG (block2, SAny mode, x basis) for a QMBL TFIsing instance; terms from the verifier's lists.
usage: python dmrg_tfim.py INSTANCE.json OUTDIR D1,D2,... [--sweeps n] [--threads t]
H = -sum zz - h sum x conserves P = prod x. Sites are stored in the x basis (charge = parity) and rotated to the
z basis (index 0 = up) on export."""
import sys, json, time, argparse, os
import numpy as np, h5py
VERIFIER = os.environ.get("VERIFIER", "verifier")          # a clone of the leaderboard's verifier
sys.path.insert(0, VERIFIER); sys.path.insert(0, os.path.join(VERIFIER, "adapters"))
from qrec_verify import mps as VM
from mps_numpy import snake_order
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyblock2.algebra.io import MPSTools
ap = argparse.ArgumentParser()
ap.add_argument("inst"); ap.add_argument("out"); ap.add_argument("Ds")
ap.add_argument("--sweeps", type=int, default=6); ap.add_argument("--first-sweeps", type=int, default=10)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--noexport", default="")
a = ap.parse_args()
inst = json.load(open(a.inst)); os.makedirs(a.out, exist_ok=True); N = inst["n_sites"]
basis, onsite, pairs = VM.hamiltonian_terms(inst)
L = int(round(N ** 0.5)); order = snake_order(L, L); pos = {s: k for k, s in enumerate(order)}
scratch = os.path.abspath(a.out) + "/scratch"
driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SAny, n_threads=a.threads, stack_mem=4 << 30)
driver.set_symmetry_groups("Z2"); Q = driver.bw.SX
driver.initialize_system(n_sites=N, vacuum=Q(0), target=Q(0), hamil_init=False)
driver.ghamil = driver.get_custom_hamiltonian([[(Q(0), 1), (Q(1), 1)]] * N,
    [{"": np.eye(2), "X": np.diag([1.0, -1.0]), "Z": np.array([[0, 1.0], [1.0, 0]])}] * N)
b = driver.expr_builder()
for i, op, c in onsite:
    assert op == "x"; b.add_term("X", [pos[i]], c)
for i, j, kind, c in pairs:
    assert kind == "zz"; b.add_term("ZZ", sorted([pos[i], pos[j]]), c)
mpo = driver.get_mpo(b.finalize(adjust_order=False), iprint=0)
t0 = time.time(); HAD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)   # HAD[s_z, p_x]

def export(ket, D, etot):
    m = MPSTools.from_block2(driver.adjust_mps(driver.copy_mps(ket, tag="EXPC"), dot=1)[0])
    key = lambda q: int(str(q).split("=")[1].split()[0])
    dims = [dict() for _ in range(N + 1)]; dims[0][0] = 1; dims[N][0] = 1; T = []
    for k in range(N):
        blocks = []
        for blk in m.tensors[k].blocks:
            q = blk.q_labels; r = np.asarray(blk.reduced)
            if k == 0: ql, qp, qr = 0, key(q[0]), key(q[1]); r = r.reshape(1, r.shape[-1])
            elif k == N - 1: ql, qp, qr = key(q[0]), key(q[1]), 0; r = r.reshape(r.shape[0], 1)
            else: ql, qp, qr = key(q[0]), key(q[1]), key(q[2]); r = r.reshape(r.shape[0], r.shape[-1])
            assert (ql + qp) % 2 == qr, (k, ql, qp, qr)
            for bd, qq, d in ((k, ql, r.shape[0]), (k + 1, qr, r.shape[1])):
                assert dims[bd].setdefault(qq, d) == d
            blocks.append((ql, qp, qr, r))
        T.append(blocks)
    offs = []
    for d in dims:
        o, c = {}, 0
        for q in sorted(d): o[q] = c; c += d[q]
        offs.append((o, c))
    path = f"{a.out}/state_D{D}.h5"
    with h5py.File(path + ".tmp", "w") as f:
        f.attrs["format"] = "qmbl-mps"; f.attrs["format_version"] = 1
        f.attrs["local_basis"] = "spin-half"; f.attrs["n_sites"] = N
        f.attrs["instance_id"] = inst["instance_id"]; f.attrs["energy"] = float(etot)
        f.attrs["producer"] = f"block2 Z2 DMRG, D={D}"
        f.create_dataset("site_order", data=np.asarray(order, dtype=np.int64))
        g = f.create_group("tensors")
        for k in range(N):
            A = np.zeros((offs[k][1], 2, offs[k + 1][1]))
            for ql, qp, qr, r in T[k]:
                A[offs[k][0][ql]:offs[k][0][ql] + r.shape[0], qp, offs[k + 1][0][qr]:offs[k + 1][0][qr] + r.shape[1]] = r
            g.create_dataset(str(k), data=np.einsum("sp,lpr->lsr", HAD, A), compression="gzip", compression_opts=1)
    os.replace(path + ".tmp", path)
    return max(c for _, c in offs)

ket = None
for D in (int(x) for x in a.Ds.split(",")):
    first = ket is None
    if first: ket = driver.get_random_mps(tag="KET", bond_dim=D, nroots=1)
    ns = a.first_sweeps if first else a.sweeps
    noises = [1e-4] * (ns - 6) + [1e-6] * 3 + [0] * 3 if first else [1e-6] * (ns - 3) + [0] * 3
    e = driver.dmrg(mpo, ket, n_sweeps=ns, bond_dims=[D] * ns, noises=noises, thrds=[1e-7] * (ns - 3) + [1e-10] * 3, iprint=1, tol=1e-11)
    kc = driver.adjust_mps(driver.copy_mps(ket, tag="EVC"), dot=1)[0]
    ee = driver.expectation(kc, mpo, kc) / driver.expectation(kc, driver.get_identity_mpo(), kc)
    print(f"RESULT D {D} E/N dmrg {e/N:.10f} stored {ee/N:.10f} E_tot {ee:.10f} t {time.time()-t0:.0f}s", flush=True)
    if str(D) not in a.noexport.split(","):
        chi = export(ket, D, ee)
        print(f"EXPORT D {D} dense chi {chi} file {os.path.getsize(f'{a.out}/state_D{D}.h5')/1e6:.1f} MB t {time.time()-t0:.0f}s", flush=True)

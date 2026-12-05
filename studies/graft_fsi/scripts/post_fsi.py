#!/usr/bin/env python3
"""Extract axial profiles from an FSI run over one cardiac cycle.

usage: post_fsi.py RUNDIR OUT.npz [--first 505 --last 1000 --inc 5]
Axial profiles are taken on the meridian y = 0 (so x = radial, y = circumferential, z = axial).
"""
import argparse
import glob
import os
import numpy as np
import vtuio

ap = argparse.ArgumentParser()
ap.add_argument("rundir"); ap.add_argument("out")
ap.add_argument("--first", type=int, default=505); ap.add_argument("--last", type=int, default=1000)
ap.add_argument("--inc", type=int, default=5); ap.add_argument("--dt", type=float, default=3.44e-4); ap.add_argument("--mu", type=float, default=0.035)
a = ap.parse_args()
R, TOL = 0.065, 2e-6


def fname(n):
    for w in (3, 4):
        f = os.path.join(a.rundir, f"result_{n:0{w}d}.vtu")
        if os.path.exists(f):
            return f
    raise FileNotFoundError(n)


steps = list(range(a.first, a.last + 1, a.inc))
d0 = vtuio.read(fname(steps[0]), conn=True)
X, conn, mid, dom = d0["X"], d0["conn"], d0["cell:Mesh_ID"], d0["cell:Domain_ID"]
solid_cells = dom > 1                      # Domain_ID is a bit mask: fluid = 1, solid = 2, 4, 8, 16
is_solid = np.zeros(len(X), bool); is_solid[np.unique(conn[solid_cells])] = True
is_fluid = np.zeros(len(X), bool); is_fluid[np.unique(conn[~solid_cells])] = True
r = np.hypot(X[:, 0], X[:, 1])

# --- solid meridian lines: inner / mid / outer node at each axial station
mer = np.where(is_solid & (abs(X[:, 1]) < TOL))[0]
zs = np.unique(np.round(X[mer, 2], 7))
lines = {k: [] for k in ("inner", "mid", "outer")}
for z in zs:
    n = mer[abs(X[mer, 2] - z) < 1e-6]
    n = n[np.argsort(r[n])]
    lines["inner"].append(n[0]); lines["mid"].append(n[len(n) // 2]); lines["outer"].append(n[-1])
lines = {k: np.array(v) for k, v in lines.items()}

# --- fluid wall nodes grouped by axial station (circumferential average)
fw = np.where(is_fluid & (abs(r - R) < TOL))[0]
fw_grp = [fw[abs(X[fw, 2] - z) < 1e-6] for z in zs]
# radial neighbours of each wall node (same theta, same z) for the velocity-gradient WSS
th = np.arctan2(X[:, 1], X[:, 0])
fl = np.where(is_fluid & (r > 0.9 * R))[0]
rs = np.sort(r[fl])[::-1]; rl = np.array([c.mean() for c in np.split(rs, np.where(-np.diff(rs) > 1e-4)[0] + 1)[:3]])   # R, r1, r2
ring = np.argmin(abs(rl[None, :] - r[fl][:, None]), 1); ok = abs(rl[ring] - r[fl]) < 1e-4
izf = np.argmin(abs(zs[None, :] - X[fl, 2][:, None]), 1); kth = np.round(th[fl] / (np.pi / 2) * 64).astype(int)
key = {(kth[j], izf[j], ring[j]): fl[j] for j in range(len(fl)) if ok[j]}
kof = {fl[j]: (kth[j], izf[j]) for j in range(len(fl))}
fw_all = np.concatenate(fw_grp); fw_iz = np.concatenate([np.full(len(g), iz) for iz, g in enumerate(fw_grp)])
nb1 = np.array([key[kof[i] + (1,)] for i in fw_all])
nb2 = np.array([key[kof[i] + (2,)] for i in fw_all])
assert len(set(nb1)) == len(nb1) and len(set(nb2)) == len(nb2) and not set(nb1) & set(nb2)
er = np.c_[np.cos(th), np.sin(th)]
cnt = np.bincount(fw_iz, minlength=len(zs))
fmer = np.array([g[np.argmin(abs(X[g, 1]))] for g in fw_grp])       # fluid wall node on the meridian

# --- solid element layers (cell von Mises, not smeared across the material interface)
cz = X[conn][:, :, 2].mean(1)
zc = 0.5 * (zs[1:] + zs[:-1])
layer = np.searchsorted(zs, cz) - 1
cr = np.hypot(X[conn][:, :, 0], X[conn][:, :, 1]).mean(1)

out = dict(z=zs, zc=zc, t=np.array(steps) * a.dt, r_mid=r[lines["mid"]], r_outer=r[lines["outer"]])
nt, nz = len(steps), len(zs)
ur = {k: np.zeros((nt, nz)) for k in lines}
sig = {k: np.zeros((nt, nz, 4)) for k in lines}        # rr, tt, zz, rz (Cauchy)
vm = {k: np.zeros((nt, nz)) for k in lines}
pw = np.zeros((nt, nz)); wss = np.zeros((nt, nz, 2))   # axial component, magnitude (circumferential mean), dyn/cm2
evm_max = np.zeros((nt, nz - 1)); evm_in = np.zeros((nt, nz - 1)); evm_mean = np.zeros((nt, nz - 1))
mer_u = np.zeros((nt, len(mer), 2)); mer_vm = np.zeros((nt, len(mer))); mer_tt = np.zeros((nt, len(mer))); mer_zz = np.zeros((nt, len(mer)))
for it, n in enumerate(steps):
    d = vtuio.read(fname(n))
    U, S = d["FS_Displacement"], d["Cauchy_stress"]
    for k, idx in lines.items():
        ur[k][it] = U[idx, 0]
        sig[k][it] = S[idx][:, [0, 1, 2, 5]]
        vm[k][it] = d["VonMises_stress"][idx]
    mer_u[it] = U[mer][:, [0, 2]]; mer_vm[it] = d["VonMises_stress"][mer]
    mer_tt[it] = S[mer, 1]; mer_zz[it] = S[mer, 2]
    pw[it] = d["Pressure"][fmer]
    # WSS = mu * d(u_z)/dn from a 3-point one-sided difference on the deformed radial line.
    # (The solver's nodal "WSS" output is not used: at the FSI interface it is ~1/3 of the
    #  value implied by the resolved velocity profile.)
    V = d["Velocity"][:, 2]; rd = r + (d["Displacement"][:, :2] * er).sum(1)     # mesh displacement on fluid nodes
    h1 = rd[fw_all] - rd[nb1]; h2 = rd[fw_all] - rd[nb2]
    v0, v1, v2 = V[fw_all], V[nb1], V[nb2]
    tau = a.mu * ((v1 - v0) * h2 / h1 - (v2 - v0) * h1 / h2) / (h2 - h1)
    wss[it, :, 0] = np.bincount(fw_iz, tau, minlength=nz) / cnt
    wss[it, :, 1] = np.bincount(fw_iz, abs(tau), minlength=nz) / cnt
    ev = d["cell:E_VonMises"]
    for l in range(nz - 1):
        m = solid_cells & (layer == l)
        evm_max[it, l] = ev[m].max(); evm_mean[it, l] = ev[m].mean()
        evm_in[it, l] = ev[m & (cr < R + 0.0026)].mean()
out.update({f"ur_{k}": v for k, v in ur.items()}, **{f"sig_{k}": v for k, v in sig.items()},
           **{f"vm_{k}": v for k, v in vm.items()}, p_wall=pw, wss=wss, evm_max=evm_max, evm_in=evm_in, evm_mean=evm_mean)
out.update(mer_r=r[mer], mer_z=X[mer, 2], mer_u=mer_u, mer_vm=mer_vm, mer_tt=mer_tt, mer_zz=mer_zz)
np.savez(a.out, **out)
isys = pw.mean(1).argmax(); idia = pw.mean(1).argmin()
print(f"{a.rundir}: {nt} frames; p range {pw.min()/1333.22:.1f}-{pw.max()/1333.22:.1f} mmHg; "
      f"systole frame t={out['t'][isys]:.4f}s; max inner ur {ur['inner'].max()*1e4:.2f} um")

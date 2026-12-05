#!/usr/bin/env python3
"""Axial profiles from a structure-only result. usage: post_struct.py RESULT.vtu OUT.npz"""
import sys
import numpy as np
import vtuio

d = vtuio.read(sys.argv[1], conn=True)
X, conn = d["X"], d["conn"]
r = np.hypot(X[:, 0], X[:, 1])
mer = np.where(abs(X[:, 1]) < 2e-6)[0]
zs = np.unique(np.round(X[mer, 2], 7))
out = dict(z=zs)
idx = {k: [] for k in ("inner", "mid", "outer")}
for z in zs:
    n = mer[abs(X[mer, 2] - z) < 1e-6]; n = n[np.argsort(r[n])]
    idx["inner"].append(n[0]); idx["mid"].append(n[len(n) // 2]); idx["outer"].append(n[-1])
for k, i in idx.items():
    i = np.array(i)
    out[f"ur_{k}"] = d["Displacement"][i, 0]
    out[f"sig_{k}"] = d["Cauchy_stress"][i][:, [0, 1, 2, 5]]     # rr, tt, zz, rz on the meridian y = 0
    out[f"vm_{k}"] = d["VonMises_stress"][i]
cz = X[conn][:, :, 2].mean(1); layer = np.searchsorted(zs, cz) - 1
ev = d["cell:E_VonMises"]
out["zc"] = 0.5 * (zs[1:] + zs[:-1])
out["evm_max"] = np.array([ev[layer == l].max() for l in range(len(zs) - 1)])
out["evm_mean"] = np.array([ev[layer == l].mean() for l in range(len(zs) - 1)])
# wall-averaged (membrane) hoop and axial stress per element layer need the tensor: use nodal mean through the wall
thr = {}
for z in zs:
    n = mer[abs(X[mer, 2] - z) < 1e-6]
    thr.setdefault("tt", []).append(d["Cauchy_stress"][n, 1].mean()); thr.setdefault("zz", []).append(d["Cauchy_stress"][n, 2].mean())
out["sig_tt_mean"] = np.array(thr["tt"]); out["sig_zz_mean"] = np.array(thr["zz"])
np.savez(sys.argv[2], **out)

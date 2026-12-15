"""Check the prestrain tube runs: wall displacement, hoop stress vs Lame, and (FSI) fluid pressure/velocity.

usage: python check.py RESULT_DIR      (e.g. A_struct/1-procs or B_fsi/4-procs)
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../graft_fsi/scripts"))
import vtuio  # noqa: E402

P0 = 14532.1                 # 109 mmHg in Pa (mm-g-s units)
RI, RO = 0.65, 0.75          # mm
lame = lambda r: P0 * RI**2 / (RO**2 - RI**2) * (1 + RO**2 / r**2)

for fn in sorted(glob.glob(os.path.join(sys.argv[1], "result_*.vtu"))):
    d = vtuio.read(fn, conn=True)
    X, conn = d["X"], d["conn"]
    dom = d.get("cell:Domain_ID", np.full(len(conn), 2))
    solid = np.zeros(len(X), bool); solid[np.unique(conn[dom > 1])] = True
    fluid = np.zeros(len(X), bool); fluid[np.unique(conn[dom <= 1])] = True
    U = d.get("FS_Displacement", d.get("Displacement"))
    r = np.hypot(X[:, 0], X[:, 1])
    ur = (U[:, 0] * X[:, 0] + U[:, 1] * X[:, 1]) / np.maximum(r, 1e-12)
    out = [f"{os.path.basename(fn)}: |u|max {1e3*np.abs(U[solid]).max():.2e} um, "
           f"u_r [{1e3*ur[solid].min():.2e}, {1e3*ur[solid].max():.2e}] um"]
    if fluid.any():
        p = d["Pressure"][fluid]; v = np.linalg.norm(d["Velocity"][fluid], axis=1)
        out.append(f"p-p0 [{(p-P0).min():.2e}, {(p-P0).max():.2e}] Pa, |v|max {v.max():.2e} mm/s")
    s = d.get("Cauchy_stress")
    if s is not None:
        if np.isnan(s).any():
            out.append("Cauchy_stress has NaN")
        else:
            th = np.arctan2(X[:, 1], X[:, 0]); c, sn = np.cos(th), np.sin(th)
            hoop = s[:, 0] * sn**2 + s[:, 1] * c**2 - 2 * s[:, 3] * sn * c
            zmid = np.abs(X[:, 2] - 0.5 * (X[solid, 2].min() + X[solid, 2].max())) < 0.05
            ri = solid & zmid & (abs(r - RI) < 1e-4); ro = solid & zmid & (abs(r - RO) < 1e-4)
            out.append(f"hoop inner {hoop[ri].mean()/1e3:.1f} (Lame {lame(RI)/1e3:.1f}), "
                       f"outer {hoop[ro].mean()/1e3:.1f} (Lame {lame(RO)/1e3:.1f}) kPa")
    print("; ".join(out))

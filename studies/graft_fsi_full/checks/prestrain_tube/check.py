"""Check the prestrain tube runs: solver log, wall displacement, hoop stress vs Lame, and (FSI) fluid
pressure/velocity.

usage: python check.py RESULT_DIR      (e.g. A_struct/1-procs, B_static/4-procs, B_flow/4-procs)

The solver does not stop on NaN or on a linear solve that failed, and a failed solve leaves the
solution unchanged, so a run at rest can look perfect. The log next to RESULT_DIR is checked first.
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts"))
import vtuio  # noqa: E402

P0 = 14532.1                 # 109 mmHg in Pa (mm-g-s units)
RI, RO = 0.65, 0.75          # mm
lame = lambda r: P0 * RI**2 / (RO**2 - RI**2) * (1 + RO**2 / r**2)

log = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "log.txt")
if os.path.exists(log):
    lines = open(log, errors="replace").read().splitlines()
    bad_ls = sum("has not converged" in l for l in lines)
    bad_nan = sum("nan" in l.lower().split("[")[-1] for l in lines if l[:4] in (" FS ", " ST ", " MS "))
    last = {}
    for l in lines:
        f = l.split()
        m = re.search(r"\[\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+?)\s*\]", l)
        if m and len(f) > 2 and f[0] in ("FS", "ST") and "-" in f[1]:
            last[f[1].split("-")[0]] = m.group(3)    # Ri/R0 at the last iteration of each step
    print(f"log: {bad_ls} linear solves not converged, {bad_nan} iteration lines with NaN; "
          f"last Ri/R0 per step: {' '.join(last.values())}")
    if bad_ls or bad_nan:
        print("FAIL: see log.txt")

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

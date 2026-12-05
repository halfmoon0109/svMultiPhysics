#!/usr/bin/env python3
"""Print inner-wall radial displacement (um) at a few axial stations. usage: ur.py result.vtu [z ...]"""
import sys, numpy as np, vtuio
d = vtuio.read(sys.argv[1]); i = vtuio.line(d, 0.065); z = d["X"][i, 2]
u = d["Displacement"][i, 0] * 1e4
for zq in [float(v) for v in sys.argv[2:]] or [0.25, 0.5, 0.75]:
    j = np.argmin(abs(z - zq)); print(f"z={z[j]:.3f} cm  ur_inner={u[j]:.3f} um  distension={u[j]/650*100:.3f} %")

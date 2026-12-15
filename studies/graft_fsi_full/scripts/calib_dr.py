#!/usr/bin/env python3
"""Radial displacement of a uniform tube after cases/calib/2_inflate (109 -> 156 mmHg).

The displacement in 2_inflate is measured from the 109 mmHg state (the prestrained mesh), so it is the
pulsatile displacement to compare with the targets (inner surface): host 39.6, CM 36.7, ST 4.6 um.
Averaged over the nodes at the inner / outer radius in the central part of the tube (away from the
fixed ends).

usage: python calib_dr.py RESULT.vtu [E_Pa TARGET_um]
  with E and the target it also prints the E for the next try (displacement taken as proportional to 1/E).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../graft_fsi/scripts"))
import vtuio  # noqa: E402

RI, RO = 0.65, 0.75      # mm
Z0, Z1 = 6.0, 11.5       # mm, central part of the 17.5 mm tube

d = vtuio.read(sys.argv[1])
X, U = d["X"], d["Displacement"]
r = np.hypot(X[:, 0], X[:, 1])
ur = (U[:, 0] * X[:, 0] + U[:, 1] * X[:, 1]) / r
mid = (X[:, 2] > Z0) & (X[:, 2] < Z1)
out = []
for name, R in (("inner", RI), ("outer", RO)):
    m = mid & (abs(r - R) < 1e-4)
    out.append(f"{name} u_r {1e3 * ur[m].mean():.2f} um (min {1e3 * ur[m].min():.2f}, max {1e3 * ur[m].max():.2f}, n {m.sum()})")
print("; ".join(out))
if len(sys.argv) == 4:
    E, target = float(sys.argv[2]), float(sys.argv[3])
    dr = 1e3 * ur[mid & (abs(r - RI) < 1e-4)].mean()
    print(f"next E = {E * dr / target:.4e} Pa (from E {E:.4e}, {dr:.2f} um -> target {target} um)")

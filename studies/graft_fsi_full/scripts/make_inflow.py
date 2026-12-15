#!/usr/bin/env python3
"""Inlet flow waveform and first RCR estimate for the graft FSI (units mm, g, s; pressure in Pa).

Waveform: Greve et al. 2006 (Am J Physiol Heart Circ Physiol 291:H1700, doi:10.1152/ajpheart.00274.2006),
Fig. 4B, rat infrarenal aorta, mean of n = 5. The 12 values below are the centres of the error bars
(t/T = 1/12 ... 12/12), read from the figure in pixels (axis calibration from the gridlines and ticks).
Their mean is 35.85 mL/min; the paper gives 35.7 +- 1.9 mL/min.

The shape is interpolated periodically with PCHIP (passes through the 12 values, adds no extrema), then
scaled to period T = 0.172 s and mean flow 0.45 mL/s. Time zero is moved to the minimum of the graft
pressure in the 0D model, where the wall state matches the 109 mmHg prestrain, so the run starts close
to its periodic state.

RCR (first estimate, to be checked with the rigid-wall pulsatile run): Rp = 0.10 Rtot; Rtot and C are
fitted so that the pressure at the graft centre is 109/156 mmHg. The 0D model adds the tube's own
Poiseuille resistance and inertance from the graft centre (8.5 mm upstream of the outlet) to the outlet.
With Rp equal to the characteristic impedance (rho c / A = 5.6 Pa s/mm3) the pulse pressure cannot go
below about 60 mmHg for this waveform, so a smaller Rp is used.

usage: python make_inflow.py OUTDIR     (writes OUTDIR/inlet_flow.dat and OUTDIR/inflow_summary.txt)
"""
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

MMHG = 133.322                     # Pa
Q_FIG = np.array([15.9, 13.0, 9.0, 95.8, 117.8, 80.1, 43.3, 13.4, 4.5, 11.2, 10.5, 15.7])  # mL/min
T = 0.172                          # s
Q_MEAN = 450.0                     # mm^3/s (0.45 mL/s)
P_DIA, P_SYS = 109.0, 156.0        # mmHg at the graft centre
RP_FRAC = 0.10                     # Rp / (Rp + Rd)
RHO, MU, R, L = 1.06e-3, 3.5e-3, 0.65, 17.5   # g/mm^3, Pa s, mm, mm
F_GRAFT = 8.5 / 17.5               # tube length fraction from the graft centre to the outlet
N_FILE, N_FOURIER = 401, 64        # time points in the file, Fourier coefficients for the solver

tk = np.arange(1, 13) / 12
shape = PchipInterpolator(np.r_[tk - 1, tk, tk + 1], np.r_[Q_FIG, Q_FIG, Q_FIG])   # periodic in t/T


def flow(t, t0=0.0):
    """Q (mm^3/s) and dQ/dt at time t (s) of the shifted waveform."""
    s = ((t + t0) / T) % 1.0
    k = Q_MEAN / Q_FIG.mean()
    return k * shape(s), k * shape.derivative()(s) / T


def zero_d(Rp, Rd, C, t0=0.0, n=4000):
    """Periodic RCR solution: capacitor pressure X, outlet and graft-centre pressure (Pa)."""
    t = np.arange(n) / n * T
    Q, dQ = flow(t, t0)
    w = 2 * np.pi * np.fft.rfftfreq(n, d=T / n)
    X = np.fft.irfft(np.fft.rfft(Q) * Rd / (1 + 1j * w * Rd * C), n=n)
    A = np.pi * R**2
    Pout = X + Rp * Q
    Pg = Pout + F_GRAFT * (8 * MU * L / (np.pi * R**4) * Q + RHO * L / A * dQ)
    return t, Q, X, Pout, Pg


def fit_rcr():
    def res(p):
        Rtot, C = p[0], np.exp(p[1])
        Pg = zero_d(RP_FRAC * Rtot, (1 - RP_FRAC) * Rtot, C)[4]
        return [Pg.min() / MMHG - P_DIA, Pg.max() / MMHG - P_SYS]
    s = least_squares(res, [35.0, np.log(0.01)], xtol=1e-12, ftol=1e-12)
    Rtot, C = s.x[0], np.exp(s.x[1])
    return RP_FRAC * Rtot, (1 - RP_FRAC) * Rtot, C


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    Rp, Rd, C = fit_rcr()
    t, Q, X, Pout, Pg = zero_d(Rp, Rd, C)
    i0 = int(np.argmin(Pg))
    t0 = t[i0]                                   # new time zero
    tf = np.linspace(0.0, T, N_FILE)
    qf, _ = flow(tf, t0)
    with open(os.path.join(out, "inlet_flow.dat"), "w") as f:
        f.write(f"{N_FILE} {N_FOURIER}\n")
        for ti, qi in zip(tf, qf):
            f.write(f"{ti:.8e} {-qi:.8e}\n")    # inflow is negative (outward normal)
    _, Qs, Xs, Po, Pgs = zero_d(Rp, Rd, C, t0)
    lines = [
        "Greve 2006 Fig. 4B (rat), digitized mL/min at t/T = 1/12..1: " + " ".join(f"{v:.1f}" for v in Q_FIG),
        f"mean {Q_FIG.mean():.2f} mL/min (paper 35.7 +- 1.9); peak/mean {Q_FIG.max() / Q_FIG.mean():.2f}",
        f"scaled: T {T} s, mean {Q_MEAN} mm3/s, max {Qs.max():.1f}, min {Qs.min():.1f} mm3/s",
        f"time zero moved to t/T = {t0 / T:.4f} of the figure (graft-centre pressure minimum)",
        f"Q(0) = {Qs[0]:.1f} mm3/s",
        "",
        f"RCR (Pa, mm3, s): Rp {Rp:.4f}  Rd {Rd:.4f}  C {C:.5e}  (Rp/Rtot {RP_FRAC}, Rd*C {Rd * C * 1e3:.0f} ms)",
        f"Initial_pressure (capacitor pressure at t = 0): {Xs[0]:.1f} Pa = {Xs[0] / MMHG:.2f} mmHg",
        f"0D graft centre: {Pgs.min() / MMHG:.1f}/{Pgs.max() / MMHG:.1f} mmHg, mean {Pgs.mean() / MMHG:.1f}; "
        f"P(0) {Pgs[0] / MMHG:.1f}",
        f"0D outlet:       {Po.min() / MMHG:.1f}/{Po.max() / MMHG:.1f} mmHg, mean {Po.mean() / MMHG:.1f}; "
        f"P(0) {Po[0] / MMHG:.1f}",
    ]
    open(os.path.join(out, "inflow_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

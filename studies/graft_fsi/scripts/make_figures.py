#!/usr/bin/env python3
"""Figures and summary table from results/*.npz.  usage: make_figures.py [cases, default: A B C]"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

CASES = sys.argv[1:] or ["A", "B", "C"]
NAME = {"A": "A  host only (control)", "B": "B  compliance-matched graft", "C": "C  stiff graft"}
SHORT = {"A": "A control", "B": "B CM", "C": "C stiff"}
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MMHG, KPA, UM = 1333.22, 1e4, 1e4
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2.0,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100})

D = {c: np.load(f"results/{c}_fsi.npz") for c in CASES}
X = {c: (D[c]["z"] - 0.5) * 10 for c in CASES}          # mm, proximal suture line = 0


def frames(d):
    pm = d["p_wall"].mean(1)
    return pm.argmin(), pm.argmax()


def at(x, y, xq):
    return y[np.argmin(abs(x - xq))]


def shade(ax):
    ax.axvspan(0, 5, color="#f2f2f2", zorder=0, lw=0)
    for v in (0, 5):
        ax.axvline(v, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)


def label_graft(ax):
    ax.text(2.5, 0.93, "graft", transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK2, fontsize=10)


summary = {}
# ------------------------------------------------------------------ Fig 1: pulsatile radial displacement
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
for c in CASES:
    d = D[c]; i0, i1 = frames(d)
    du = (d["ur_inner"][i1] - d["ur_inner"][i0]) * UM
    for ax in axs:
        ax.plot(X[c], du, color=COL[c], label=NAME[c])
    x = X[c]
    far_h, far_g, sut, sut2 = at(x, du, -2.5), at(x, du, 2.5), at(x, du, 0.0), at(x, du, 5.0)
    step = far_h - far_g
    tl_h = tl_g = float("nan")
    if abs(step) > 5:
        m = (x < 0) & (x > -2.5); dev = abs(du[m] - far_h) > 0.05 * abs(step); tl_h = -x[m][dev].min()
        m = (x > 0) & (x < 2.5); dev = abs(du[m] - far_g) > 0.05 * abs(step); tl_g = x[m][dev].max()
    summary[c] = dict(du_host_um=far_h, du_graft_um=far_g, du_suture_prox_um=sut, du_suture_dist_um=sut2,
                      transition_host_mm=tl_h, transition_graft_mm=tl_g,
                      p_dia_mmHg=d["p_wall"][i0].mean() / MMHG, p_sys_mmHg=d["p_wall"][i1].mean() / MMHG)
# thin-shell reference values (static, 47 mmHg)
axs[1].plot([0], [11.0], marker="D", ms=8, mfc="white", mec=INK, mew=1.5, ls="none", zorder=5)
axs[1].annotate("thin-shell model\n(stiff, suture line): 11.0 µm", (0, 11.0), (0.25, 20), color=INK2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
for ax in axs:
    shade(ax); ax.set_xlabel("axial position from proximal suture line (mm)"); ax.set_ylim(0, None)
axs[0].set_xlim(-4, 10)
axs[0].set_ylabel("pulsatile radial displacement, inner wall (µm)")
axs[0].set_title("Wall motion over the pulse (diastole → systole)")
axs[1].set_title("Proximal junction, enlarged"); axs[1].set_xlim(-1.5, 1.5)
label_graft(axs[0]); axs[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.45))
fig.tight_layout(); fig.savefig("figures/fig1_displacement.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 2: wall stress at systole
fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
panels = [("sig_inner", 1, "Circumferential stress, inner surface"), ("sig_inner", 2, "Axial stress, inner surface"),
          ("sig_outer", 2, "Axial stress, outer surface"), ("vm_inner", None, "von Mises stress, inner surface")]
for ax, (key, comp, title) in zip(axs.ravel(), panels):
    for c in CASES:
        d = D[c]; i0, i1 = frames(d)
        y = d[key][i1] if comp is None else d[key][i1][:, comp]
        ax.plot(X[c], y / KPA, color=COL[c], label=NAME[c])
    shade(ax); ax.set_title(title); ax.set_xlim(-2, 7)
for ax in axs[:, 0]:
    ax.set_ylabel("Cauchy stress at systole (kPa)")
for ax in axs[1]:
    ax.set_xlabel("axial position from proximal suture line (mm)")
label_graft(axs[0, 0]); label_graft(axs[0, 1])
axs[0, 0].legend(loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig2_stress.png"); plt.close(fig)
for c in CASES:
    d = D[c]; i0, i1 = frames(d); x = X[c]
    s = summary[c]
    for nm, y in (("hoop_inner", d["sig_inner"][i1][:, 1]), ("axial_inner", d["sig_inner"][i1][:, 2]),
                  ("axial_outer", d["sig_outer"][i1][:, 2]), ("vm_inner", d["vm_inner"][i1]), ("vm_outer", d["vm_outer"][i1])):
        far = at(x, y, -2.5) / KPA
        for jn, x0 in (("prox", 0.0), ("dist", 5.0)):
            m = abs(x - x0) <= 1.0
            pk = y[m][np.argmax(abs(y[m]))] / KPA if "axial" in nm else y[m].max() / KPA
            s[f"{nm}_{jn}_peak_kPa"] = pk
            s[f"{nm}_{jn}_min_kPa"] = y[m].min() / KPA
        s[f"{nm}_host_far_kPa"] = far
        s[f"{nm}_graft_mid_kPa"] = at(x, y, 2.5) / KPA
    # pulsatile (systole - diastole) components, to compare with the static shell model
    dz_in = (d["sig_inner"][i1][:, 2] - d["sig_inner"][i0][:, 2]) / KPA
    dz_out = (d["sig_outer"][i1][:, 2] - d["sig_outer"][i0][:, 2]) / KPA
    dh = (d["sig_mid"][i1][:, 1] - d["sig_mid"][i0][:, 1]) / KPA
    m = abs(x) <= 1.0
    s["pulse_axial_inner_peak_dev_kPa"] = float(np.max(np.abs(dz_in[m] - at(x, dz_in, -2.5))))
    s["pulse_axial_outer_peak_dev_kPa"] = float(np.max(np.abs(dz_out[m] - at(x, dz_out, -2.5))))
    s["pulse_hoop_mid_host_kPa"] = float(at(x, dh, -2.5))

# ------------------------------------------------------------------ Fig 3: TAWSS and OSI
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
for c in CASES:
    d = D[c]; w = d["wss"]; x = X[c]
    tawss = w[:, :, 1].mean(0); osi = 0.5 * (1 - abs(w[:, :, 0].mean(0)) / np.maximum(tawss, 1e-30))
    m = (x > -4.0) & (x < 9.5)                      # drop the inlet / outlet boundary zones
    axs[0].plot(x[m], tawss[m] / 10, color=COL[c], label=NAME[c]); axs[1].plot(x[m], osi[m], color=COL[c], label=NAME[c])
    s = summary[c]
    for nm, lo, hi in (("junction_prox", -1, 1), ("junction_dist", 4, 6), ("graft_mid", 1.5, 3.5), ("host_prox", -3.5, -1.5)):
        mm = (x >= lo) & (x <= hi)
        s[f"tawss_{nm}_Pa"] = float(np.trapezoid(tawss[mm], x[mm]) / (x[mm][-1] - x[mm][0]) / 10)
        s[f"osi_{nm}"] = float(np.trapezoid(osi[mm], x[mm]) / (x[mm][-1] - x[mm][0]))
    mm = abs(x) <= 1.0
    s["tawss_junction_prox_min_Pa"] = float(tawss[mm].min() / 10); s["tawss_junction_prox_max_Pa"] = float(tawss[mm].max() / 10)
    s["osi_max"] = float(osi[m].max())
for ax in axs:
    shade(ax); ax.set_xlabel("axial position from proximal suture line (mm)")
axs[0].set_title("Time-averaged wall shear stress"); axs[0].set_ylabel("TAWSS (Pa)")
axs[1].set_title("Oscillatory shear index"); axs[1].set_ylabel("OSI (–)")
axs[1].set_ylim(0, max(0.05, axs[1].get_ylim()[1]))
label_graft(axs[0]); axs[0].legend(loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig3_wss_osi.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 4: deformed wall with von Mises contour
fig, axs = plt.subplots(len(CASES), 1, figsize=(11, 2.3 * len(CASES) + 0.6), sharex=True)
axs = np.atleast_1d(axs)
SCALE = 5
vmax = max(np.percentile(D[c]["mer_vm"][frames(D[c])[1]], 99.8) for c in CASES) / KPA
for ax, c in zip(axs, CASES):
    d = D[c]; i0, i1 = frames(d)
    r0, z0 = d["mer_r"], d["mer_z"]
    u = d["mer_u"][i1] - d["mer_u"][i0]
    zz, rr = (z0 + SCALE * u[:, 1] - 0.5) * 10, (r0 + SCALE * u[:, 0]) * 10
    tri = Triangulation((z0 - 0.5) * 10, r0 * 10 * 20)          # triangulate in stretched reference coordinates
    zc, rc = z0[tri.triangles].mean(1), r0[tri.triangles].mean(1)
    rout = np.where((zc > 0.5) & (zc < 1.0), d["r_outer"][np.argmin(abs(d["z"] - 0.75))], d["r_outer"][0])
    edge = np.ptp(z0[tri.triangles], axis=1) > 0.021
    tri2 = Triangulation(zz, rr, tri.triangles, mask=(rc > rout) | edge)
    cs = ax.tricontourf(tri2, d["mer_vm"][i1] / KPA, levels=np.linspace(0, vmax, 13), cmap="Blues", extend="max")
    ax.plot((z0[d["mer_r"] < 0.0651] - 0.5) * 10, np.full((d["mer_r"] < 0.0651).sum(), 0.65), color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(-2, 7); ax.set_ylim(0.62, 1.0); ax.grid(False)
    ax.set_ylabel("radius (mm)"); ax.set_title(NAME[c], fontsize=11)
axs[-1].set_xlabel("axial position from proximal suture line (mm)")
cb = fig.colorbar(cs, ax=axs.tolist(), fraction=0.025, pad=0.02); cb.set_label("von Mises stress at systole (kPa)"); cb.outline.set_visible(False)
fig.suptitle(f"Wall section at systole — pulse displacement drawn ×{SCALE}; dashed line: diastolic inner wall", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, fontweight="bold")
fig.savefig("figures/fig4_contour.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig 5: pressure-diameter loops and compliance
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (nm, xq) in zip(axs, (("Proximal host (−2.5 mm)", -2.5), ("Graft segment centre (+2.5 mm)", 2.5), ("Distal host (+7.5 mm)", 7.5))):
    for c in CASES:
        d = D[c]; j = np.argmin(abs(X[c] - xq))
        p = d["p_wall"][:, j] / MMHG; dia = 2 * (0.065 + d["ur_inner"][:, j]) * 10
        ax.plot(np.r_[p, p[0]], np.r_[dia, dia[0]], color=COL[c], label=NAME[c])
        i0, i1 = p.argmin(), p.argmax()
        comp = (dia.max() - dia.min()) / dia.min() / (p.max() - p.min()) * 1e4
        summary[c][f"compliance_{['host_prox', 'graft', 'host_dist'][list(axs).index(ax)]}_pct_per_100mmHg"] = float(comp)
        summary[c][f"distension_{['host_prox', 'graft', 'host_dist'][list(axs).index(ax)]}_pct"] = float((dia.max() - dia.min()) / dia.min() * 100)
    ax.set_title(nm, fontsize=11); ax.set_xlabel("wall pressure (mmHg)")
axs[0].set_ylabel("inner diameter (mm)"); axs[0].legend(fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig5_pressure_diameter.png"); plt.close(fig)

json.dump({c: {k: float(v) for k, v in s.items()} for c, s in summary.items()}, open("results/summary.json", "w"), indent=1)
for k in summary[CASES[0]]:
    print(f"{k:42s}" + "".join(f"{summary[c][k]:12.3f}" for c in CASES))

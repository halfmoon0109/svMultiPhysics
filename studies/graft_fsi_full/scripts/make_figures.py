"""Figures of the graft FSI set-up: geometry and boundary conditions, inlet waveform and run plan,
outlet RCR with its 0D pressures, and the MULF prestrain procedure with the Step A convergence.
Also writes the pictures and data the slide deck uses (deck_*.png, deck_data.json).

usage: python make_figures.py OUTDIR [--font PATH_TO_KOREAN_TTF] [--deck DECKDIR]
Needs numpy, scipy, matplotlib and a font with Hangul (NanumGothic, Noto Sans CJK KR, ...).
The inlet curve is cases/inflow/inlet_flow.dat as the solver reads it; the 0D curves come from
make_inflow.py (same folder); the Step A residuals are copied from the cluster log of
A_host 1_prestrain (64 ranks, fsils GMRES), see STEP_A_LOG below.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Wedge, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_inflow as mi  # noqa: E402

INFLOW_FILE = os.path.join(HERE, "..", "cases", "inflow", "inlet_flow.dat")

# Ri/R0 of every Newton iteration in the A_host Step A log (column 'Ri/R0'), step by step.
# Steps 4-15 repeat 3.499e-15 with no linear iterations.
STEP_A_LOG = [[1.000e+00, 2.071e+00, 1.201e-02],
              [7.001e-07, 6.536e-09, 1.013e-09],
              [3.730e-15]] + [[3.499e-15]] * 12

TXT, TXT2, AXIS, GRID = "#191919", "#666666", "#9c9c9c", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LUMEN, BAND = "#eaf2fc", "#f2f2f2"

DT = 1.72e-4
MMHG = mi.MMHG
RI, H = 0.65, 0.10                      # mm
ZJ = (6.5, 11.5)                        # junctions (mm)
LTOT = 17.5
FS = 10.5                               # base font size of the drawings


def setup_font(path):
    cands = [path] if path else []
    cands += [f.fname for f in font_manager.fontManager.ttflist
              if any(k in f.name for k in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun"))]
    for p in cands:
        if p and os.path.exists(p):
            font_manager.fontManager.addfont(p)
            bold = p.replace(".ttf", "Bold.ttf")         # NanumGothic.ttf -> NanumGothicBold.ttf
            if os.path.exists(bold):
                font_manager.fontManager.addfont(bold)
            name = font_manager.FontProperties(fname=p).get_name()
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]   # DejaVu for glyphs the first font lacks
            return name
    sys.exit("no Korean font found: pass --font PATH")


def style():
    plt.rcParams.update({
        "font.size": FS, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.labelcolor": TXT, "text.color": TXT,
        "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "axes.unicode_minus": False, "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans", "mathtext.default": "rm",   # math (sub/superscripts) in DejaVu
    })


def pow10(v, _=None):
    return f"$10^{{{round(np.log10(v))}}}$"


# ---------------------------------------------------------------- drawing helpers
def resistor(ax, x0, x1, y, n=6, amp=0.2):
    xs = np.linspace(x0, x1, n + 2)
    ys = np.r_[y, y + amp * (-1.0) ** np.arange(n), y]
    ax.plot(xs, ys, color=TXT, lw=1.4, solid_joinstyle="miter")


def ground(ax, x, y, w=0.45):
    for k, f in enumerate((1.0, 0.62, 0.28)):
        ax.plot([x - w * f / 2, x + w * f / 2], [y - 0.13 * k] * 2, color=TXT, lw=1.4)


def capacitor(ax, x, ytop, ybot, w=0.7, gap=0.16):
    ym = 0.5 * (ytop + ybot)
    ax.plot([x, x], [ytop, ym + gap / 2], color=TXT, lw=1.4)
    ax.plot([x, x], [ym - gap / 2, ybot], color=TXT, lw=1.4)
    for yy in (ym + gap / 2, ym - gap / 2):
        ax.plot([x - w / 2, x + w / 2], [yy, yy], color=TXT, lw=2.2)


def rcr_circuit(ax, x0, y0, s=1.0, fs=FS):
    """Outlet RCR drawn from (x0, y0) to the right."""
    xp0, xp1 = x0 + 0.7 * s, x0 + 2.1 * s
    xn = x0 + 2.8 * s
    xd0, xd1 = x0 + 3.5 * s, x0 + 4.9 * s
    xe = x0 + 5.6 * s
    yg = y0 - 1.55 * s
    ax.plot([x0, xp0], [y0, y0], color=TXT, lw=1.4)
    resistor(ax, xp0, xp1, y0, amp=0.18 * s)
    ax.plot([xp1, xd0], [y0, y0], color=TXT, lw=1.4)
    resistor(ax, xd0, xd1, y0, amp=0.18 * s)
    ax.plot([xd1, xe, xe], [y0, y0, yg], color=TXT, lw=1.4)
    capacitor(ax, xn, y0, yg, w=0.7 * s, gap=0.18 * s)
    ax.plot([xn], [y0], "o", color=TXT, ms=4)
    ground(ax, xn, yg, w=0.5 * s)
    ground(ax, xe, yg, w=0.5 * s)
    ax.text(0.5 * (xp0 + xp1), y0 + 0.3 * s, "$R_p$ = 3.648", ha="center", va="bottom", fontsize=fs)
    ax.text(0.5 * (xd0 + xd1), y0 + 0.3 * s, "$R_d$ = 32.83", ha="center", va="bottom", fontsize=fs)
    ax.text(xn - 0.45 * s, 0.5 * (y0 + yg), "C = 0.02295", ha="right", va="center", fontsize=fs)
    ax.text(xn + 0.12 * s, y0 - 0.38 * s, "$P_C$", ha="left", va="center", fontsize=fs - 1, color=TXT2)
    ax.text(xe + 0.2 * s, yg + 0.35 * s, "$P_d$ = 0", ha="left", va="center", fontsize=fs)


def bracket(ax, z0, z1, y, text, dy=0.13, fs=FS - 0.5, color=TXT):
    ax.plot([z0, z0, z1, z1], [y + dy, y, y, y + dy], color=color, lw=1.0)
    ax.text(0.5 * (z0 + z1), y - 0.12, text, ha="center", va="top", fontsize=fs, color=color, linespacing=1.15)


def note(ax, x, y, text, xy=None, ha="left", fs=FS, color=TXT):
    if xy is None:
        ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color)
    else:
        ax.annotate(text, xy=xy, xytext=(x, y), ha=ha, va="center", fontsize=fs, color=color, linespacing=1.3,
                    arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9, shrinkA=2, shrinkB=1))


# ---------------------------------------------------------------- geometry drawings
def draw_schematic(ax):
    S = 2.5                                  # radial exaggeration
    ri, ro = RI * S, (RI + H) * S
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-8.0, 27.4)
    ax.set_ylim(-4.25, 3.85)

    ax.add_patch(Rectangle((0, -ri), LTOT, 2 * ri, fc=LUMEN, ec="none"))
    segs = [(0.0, 1.5, BLUE, 0.45), (1.5, 6.5, BLUE, 1.0), (6.5, 11.5, ORANGE, 1.0),
            (11.5, 16.5, BLUE, 1.0), (16.5, 17.5, BLUE, 0.45)]
    for z0, z1, c, a in segs:
        for y0 in (ri, -ro):
            ax.add_patch(Rectangle((z0, y0), z1 - z0, ro - ri, fc=c, ec="none", alpha=a))
    ax.plot([0, LTOT], [0, 0], color=AXIS, lw=0.8, ls=(0, (8, 3, 2, 3)))
    for zj in ZJ:
        ax.plot([zj, zj], [-ro, ro], color=TXT2, lw=0.9, ls=(0, (3, 2)))
        ax.text(zj, ro + 0.12, "접합부", ha="center", va="bottom", fontsize=FS - 1, color=TXT2)

    # inlet: parabolic profile
    amp = 1.5
    for y in np.linspace(-0.86, 0.86, 7) * ri:
        ln = amp * (1 - (y / ri) ** 2)
        ax.annotate("", xy=(0.08 + ln, y), xytext=(0.08, y),
                    arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.1, mutation_scale=7, shrinkA=0, shrinkB=0))
    yy = np.linspace(-ri, ri, 60)
    ax.plot(0.08 + amp * (1 - (yy / ri) ** 2), yy, color=TXT, lw=1.0)
    ax.text(-0.75, 0.1, "입구 (유체 inlet 면)\n유량 Q(t) 지정: Greve 2006 쥐 파형\n평균 450, 최대 1479 mm$^3$/s\n"
            "포물선 분포, Impose_flux", ha="right", va="center", fontsize=FS, linespacing=1.4)

    ax.annotate("", xy=(10.4, 0), xytext=(7.6, 0),
                arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.6, mutation_scale=12))
    ax.text(9.0, 0.22, "흐름 +z", ha="center", va="bottom", fontsize=FS, color=TXT2)

    # wall end constraints
    for zc, sgn in ((0.0, -1), (LTOT, 1)):
        for y0 in (ri, -ro):
            ax.add_patch(Rectangle((zc if sgn > 0 else zc - 0.32, y0 - 0.06), 0.32, ro - ri + 0.12,
                                   fc="none", ec=TXT2, lw=0, hatch="/////"))
            ax.plot([zc, zc], [y0, y0 + ro - ri], color=TXT, lw=1.6)
    note(ax, -5.6, 3.2, "벽 끝면 고리: z 고정\n+ 일부 절점 x 또는 y 고정", xy=(-0.2, ro))

    # outlet RCR
    rcr_circuit(ax, LTOT, 0.0, s=1.25)
    ax.text(LTOT + 3.5, 1.3, "출구 (유체 outlet 면): RCR", ha="center", va="bottom", fontsize=FS + 0.5, weight="bold")
    ax.text(LTOT + 1.2, -2.35, "R: Pa·s/mm$^3$,  C: mm$^3$/Pa\n$P_C$(0) = 14072.1 Pa (105.6 mmHg)",
            ha="left", va="top", fontsize=FS - 0.5, color=TXT2, linespacing=1.4)

    note(ax, 2.4, 3.2, "외면: 자유면\n(외압 0, 주변 조직 지지 없음)", xy=(3.6, ro))
    note(ax, 9.6, 3.2, "유체–벽 경계: 절점 공유 (Add_projection)\n속도 연속(no-slip), 힘 평형", xy=(14.0, ri))

    yb = -ro - 0.35
    for z0, z1, t in [(0, 1.5, "입구 연장\n1.5"), (1.5, 6.5, "host 5"), (6.5, 11.5, "graft 5"),
                      (11.5, 16.5, "host 5"), (16.5, 17.5, "출구\n연장 1")]:
        bracket(ax, z0, z1, yb, t)
    yd = yb - 1.3
    for z0, z1, t in [(0, 6.5, "DOMAIN_ID 1 (host 근위)"), (6.5, 11.5, "DOMAIN_ID 2 (graft)"),
                      (11.5, 17.5, "DOMAIN_ID 3 (host 원위)")]:
        bracket(ax, z0 + 0.05, z1 - 0.05, yd, t, color=TXT2)
    ax.text(-0.75, yb - 0.4, "길이 (mm)", ha="right", va="center", fontsize=FS - 0.5, color=TXT2)


def draw_ring(ax, fs=FS, footnote=True):
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.3, 1.15)
    ax.add_patch(Wedge((0, 0), RI + H, 0, 360, width=H, fc="#cfcfcf", ec="none"))
    for a in (0, 180):
        ax.add_patch(Wedge((0, 0), RI + H + 0.015, a - 9, a + 9, width=H + 0.03, fc=TXT, ec="none"))
    for a in (90, 270):
        ax.add_patch(Wedge((0, 0), RI + H + 0.015, a - 9, a + 9, width=H + 0.03, fc="white", ec=TXT,
                           lw=1.0, hatch="xxxx"))
    for xy, t in (((0.42, 0), "x"), ((0, 0.42), "y")):
        ax.annotate("", xy=xy, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1, mutation_scale=8))
        ax.text(xy[0] * 1.12, xy[1] * 1.12, t, ha="center", va="center", fontsize=fs - 1, color=TXT2)
    note(ax, 0.98, 0.36, "fixy: y, z 고정\n(θ = 0°, 180°)", xy=(0.75, 0.02), fs=fs - 0.5)
    note(ax, -1.0, 1.0, "fixx: x, z 고정 (θ = 90°, 270°)", xy=(-0.06, 0.76), fs=fs - 0.5)
    note(ax, 0.62, -1.0, "나머지 고리: z만 고정", xy=(0.48, -0.53), fs=fs - 0.5)
    if footnote:
        ax.text(-1.75, -1.25, "강체 운동만 막고 반경 팽창은 자유", ha="left", va="bottom", fontsize=fs - 1, color=TXT2)


# ---------------------------------------------------------------- figure 1
def fig_geometry(out):
    fig = plt.figure(figsize=(14, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], width_ratios=[1.0, 1.3, 1.2],
                          hspace=0.08, wspace=0.16)
    ax = fig.add_subplot(gs[0, :])
    draw_schematic(ax)
    ax.set_title("(a) 형상과 경계조건 (세 케이스 공통) · 내반경 0.65 mm, 벽 두께 0.1 mm (host = graft) · "
                 "반경 방향 2.5배 확대", pad=4)

    ax = fig.add_subplot(gs[1, 0])
    draw_ring(ax, fs=FS - 0.5)
    ax.set_title("(b) 벽 끝면 고리 구속 (입구·출구 쪽 같음)", pad=2)

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(c) 초기조건과 그 밖의 설정 (2_fsi)", pad=2)
    rows = [("유체 초기", "속도 0, 압력 14532.1 Pa (109 mmHg) 균일"),
            ("벽 초기", "prestrain 적용, 변위 0 (109 mmHg 평형, 그림 4)"),
            ("RCR 초기", "커패시터 압력 14072.1 Pa (105.6 mmHg)"),
            ("시작 과도", "첫 step 유량 0 → 113 mm$^3$/s: 1주기는 버림"),
            ("Step A 하중", "벽 내면 14532.1 Pa 고정 하중 (follower 아님)"),
            ("mesh(ALE)", "유체 mesh가 벽을 따라 움직임\n입구·출구 면 z 고정, 반경 자유, ν = 0.3"),
            ("유체", "ρ 1.06×10$^{-3}$ g/mm$^3$, μ 3.5×10$^{-3}$ Pa·s (뉴턴 유체)")]
    y = 0.93
    for k, v in rows:
        ax.text(0.0, y, k, ha="left", va="top", fontsize=FS - 0.5, weight="bold")
        ax.text(0.24, y, v, ha="left", va="top", fontsize=FS - 0.5, linespacing=1.35)
        y -= 0.125 if "\n" not in v else 0.19

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(d) 케이스별 차이: graft 탄성계수만", pad=2)
    cols = [0.0, 0.25, 0.53, 0.8]
    for x, t in zip(cols, ["케이스", "host\n(영역 1, 3)", "graft\n(영역 2)", "graft\n/host"]):
        ax.text(x, 0.93, t, ha="left", va="top", fontsize=FS - 0.5, weight="bold", linespacing=1.25)
    ax.plot([0, 1], [0.78, 0.78], color=AXIS, lw=0.8)
    y = 0.73
    for row in [("A_host", "0.875 MPa", "0.875 MPa", "1.00"), ("B_cm", "0.875 MPa", "0.927 MPa", "1.06"),
                ("C_st", "0.875 MPa", "5.75 MPa", "6.57")]:
        for x, t in zip(cols, row):
            ax.text(x, y, t, ha="left", va="top", fontsize=FS - 0.5)
        y -= 0.115
    ax.plot([0, 1], [y + 0.035, y + 0.035], color=AXIS, lw=0.8)
    ax.text(0.0, y - 0.02, "공통: neoHookean + M94, ν = 0.45, ρ = 1.1×10$^{-3}$ g/mm$^3$\n"
            "E는 coarse mesh(level 0.6)에서 보정, level 1.0 재보정 안 함\n"
            "B_cm = compliance-matched, C_st = stiff graft",
            ha="left", va="top", fontsize=FS - 1, color=TXT2, linespacing=1.45)
    fig.savefig(os.path.join(out, "fig1_geometry_bc.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def read_inflow():
    d = np.loadtxt(INFLOW_FILE, skiprows=1)
    return d[:, 0], -d[:, 1]


def fig_inflow(out, t0):
    T = mi.T
    t, Q = read_inflow()
    k = mi.Q_MEAN / mi.Q_FIG.mean()
    tk = ((mi.tk - t0 / T) % 1.0) * T
    qk = mi.Q_FIG * k
    imax, imin = int(np.argmax(Q)), int(np.argmin(Q))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.8), gridspec_kw=dict(height_ratios=[1.25, 1.0], hspace=0.78))
    a1.set_title("(a) 입구 유량 Q(t), 한 주기 (T = 0.172 s, 349회/분)", pad=30)
    a1.axhline(mi.Q_MEAN, color=TXT2, lw=1.0, ls=(0, (4, 3)))
    a1.plot(t, Q, color=BLUE, label="입력 파일 inlet_flow.dat (401점, 평균 450 mm$^3$/s로 스케일)")
    a1.plot(tk, qk, "o", ms=8, mfc="white", mec=BLUE, mew=1.6,
            label="Greve 2006 Fig. 4B에서 읽은 12점 (n = 5 평균, 같은 배율)")
    a1.text(T * 0.995, mi.Q_MEAN + 25, "평균 450 mm$^3$/s (0.45 mL/s)", ha="right", va="bottom", fontsize=FS - 1,
            color=TXT2)
    a1.annotate(f"최대 {Q[imax]:.1f} mm$^3$/s\nt = {t[imax]:.4f} s (step {t[imax] / DT:.0f})",
                xy=(t[imax], Q[imax]), xytext=(t[imax] + 0.017, Q[imax] - 60), fontsize=FS - 0.5, va="top",
                arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9))
    a1.annotate(f"최소 {Q[imin]:.1f} mm$^3$/s\nt = {t[imin]:.3f} s (step {t[imin] / DT:.0f})",
                xy=(t[imin], Q[imin]), xytext=(t[imin] + 0.012, 250), fontsize=FS - 0.5, va="bottom",
                arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9))
    a1.annotate(f"Q(0) = {Q[0]:.0f} mm$^3$/s\n0D graft 압력 최저 시점을 t = 0으로",
                xy=(0, Q[0]), xytext=(0.013, 230), fontsize=FS - 0.5, va="bottom",
                arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9))
    a1.set_xlim(0, T)
    a1.set_ylim(0, 1650)
    a1.set_xlabel("시간 t (s)")
    a1.set_ylabel("유량 Q (mm$^3$/s)")
    top = a1.secondary_xaxis("top", functions=(lambda x: x / DT, lambda s: s * DT))
    top.set_xlabel("주기 안의 time step (dt = T/1000 = 1.72×10$^{-4}$ s)", color=TXT2, fontsize=FS - 1)
    top.tick_params(colors=TXT2)
    a1.legend(loc="upper right", fontsize=FS - 1.5, handlelength=1.8)
    a1.text(0.0, -0.17, "유입이라 파일에는 음수로 저장. 솔버는 Fourier 64개로 재구성(오차 최대 0.89 mm$^3$/s).\n"
            "단면 평균 유속: 평균 0.34 m/s, 최고 1.11 m/s. 역류 없음",
            transform=a1.transAxes, fontsize=FS - 1.5, color=TXT2, va="top", linespacing=1.4)

    steps = np.arange(2001)
    Q2, _ = mi.flow(steps * DT, t0)
    a2.set_title("(b) 실행 계획: 2주기 = 2000 step, 2주기째만 저장", pad=30)
    a2.axvspan(0, 1000, color=BAND, lw=0)
    a2.axvspan(1000, 2000, color=LUMEN, lw=0)
    a2.plot(steps, Q2, color=BLUE, lw=1.6)
    a2.text(500, 1560, "1주기: 버림 (시작 과도 상태)", ha="center", va="top", fontsize=FS - 0.5)
    a2.text(1500, 1560, "2주기: 저장 (step 1000부터 10 step마다, VTU 101개)", ha="center", va="top", fontsize=FS - 0.5)
    for s in (1000, 2000):
        a2.axvline(s, color=TXT, lw=1.2)
        a2.text(s - 12, 900, f"restart\nstep {s}", ha="right", va="center", fontsize=FS - 1)
    a2.set_xlim(0, 2000)
    a2.set_ylim(0, 1650)
    a2.set_xticks(np.arange(0, 2001, 250))
    a2.set_xlabel("time step")
    a2.set_ylabel("유량 Q (mm$^3$/s)")
    top = a2.secondary_xaxis("top", functions=(lambda x: x * DT, lambda s: s / DT))
    top.set_xlabel("시간 (s)", color=TXT2, fontsize=FS - 1)
    top.tick_params(colors=TXT2)
    a2.text(0.0, -0.24, "3주기로 늘리려면 Number_of_time_steps 3000. 도중에 멈출 때는 2_fsi에 STOP_SIM 파일\n"
            "(echo N > STOP_SIM이면 step N에서 restart를 쓰고 멈춤)",
            transform=a2.transAxes, fontsize=FS - 1.5, color=TXT2, va="top", linespacing=1.4)
    fig.savefig(os.path.join(out, "fig2_inlet_flow.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
RCR_LINES = [("식", ""),
             ("", "$P_{out} = P_C + R_p\\,Q$"),
             ("", "$C\\,dP_C/dt = Q - P_C/R_d$"),
             ("값 (mm, g, s 단위)", ""),
             ("", "$R_p$ = 3.6478 Pa·s/mm$^3$"),
             ("", "$R_d$ = 32.8301 Pa·s/mm$^3$"),
             ("", "C = 2.29539×10$^{-2}$ mm$^3$/Pa"),
             ("", "$R_d C$ = 754 ms,  $R_p/(R_p+R_d)$ = 0.10"),
             ("", "$P_d$ = 0,  $P_C$(0) = 14072.1 Pa"),
             ("맞춘 방법", ""),
             ("", "입구 파형 + 관 저항·관성(graft 중앙→출구 8.5 mm)\n+ RCR의 0D 모델에서 graft 중앙\n"
                  "109/156 mmHg가 되게 $R_p+R_d$와 C를 맞춤"),
             ("", "$R_p$를 특성 임피던스(5.6)로 두면\n맥압이 60 mmHg 아래로 안 내려가 0.10으로 둠"),
             ("", "관 벽 compliance ≈ 4.5×10$^{-4}$ mm$^3$/Pa = C의 2%")]


def zero_d_curves(rcr, t0):
    Rp, Rd, C = rcr
    t, Q, X, Pout, Pg = mi.zero_d(Rp, Rd, C, t0)
    Qd = X / Rd
    return t, Q, X, Pout, Pg, Qd, Q - Qd


def fig_rcr(out, rcr, t0):
    t, Q, X, Pout, Pg, Qd, Qc = zero_d_curves(rcr, t0)
    fig = plt.figure(figsize=(13, 8.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 1.35], height_ratios=[1, 1], hspace=0.5, wspace=0.17)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.4, 7.4)
    ax.set_ylim(-9.6, 2.0)
    ax.set_title("(a) 출구 RCR 회로와 값", pad=2)
    ax.add_patch(Rectangle((-1.3, -0.45), 1.3, 0.9, fc=LUMEN, ec=AXIS, lw=0.8))
    ax.text(-0.65, 0, "출구\n면", ha="center", va="center", fontsize=FS - 1)
    ax.annotate("", xy=(0.55, 0.62), xytext=(-0.25, 0.62), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.2))
    ax.text(0.15, 0.75, "Q", ha="center", va="bottom", fontsize=FS, color=TXT2)
    rcr_circuit(ax, 0.0, 0.0, s=1.1, fs=FS - 0.5)
    y = -2.45
    for h, v in RCR_LINES:
        if h:
            ax.text(-1.3, y, h, ha="left", va="top", fontsize=FS, weight="bold")
            y -= 0.52
        else:
            ax.text(-1.0, y, v, ha="left", va="top", fontsize=FS - 0.5, linespacing=1.35)
            y -= 0.5 + 0.44 * v.count("\n")

    a1 = fig.add_subplot(gs[0, 1])
    a1.set_title("(b) 0D 모델 압력, 한 주기 (강체 관 + RCR, FSI 결과 아님)", pad=30)
    for yv in (109, 156):
        a1.axhline(yv, color=TXT2, lw=1.0, ls=(0, (4, 3)))
        a1.text(mi.T * 1.005, yv, f"목표\n{yv}", ha="left", va="center", fontsize=FS - 1.5, color=TXT2,
                clip_on=False, linespacing=1.1)
    a1.plot(t, Pg / MMHG, color=BLUE, label="graft 중앙")
    a1.plot(t, Pout / MMHG, color=ORANGE, label="출구 ($P_{out}$)")
    a1.plot(t, X / MMHG, color=AQUA, label="커패시터 ($P_C$)")
    i = int(0.05 / mi.T * len(t))
    a1.text(t[i] + 0.003, Pg[i] / MMHG + 0.8, f"graft 중앙 {Pg.min() / MMHG:.0f}/{Pg.max() / MMHG:.0f}",
            fontsize=FS - 1, ha="left", va="bottom")
    j = int(0.105 / mi.T * len(t))
    a1.text(t[j], Pout[j] / MMHG + 2.5, f"출구 {Pout.min() / MMHG:.1f}/{Pout.max() / MMHG:.1f}", fontsize=FS - 1)
    m = int(0.06 / mi.T * len(t))
    a1.text(t[m], X[m] / MMHG - 1.5, "커패시터", fontsize=FS - 1, ha="center", va="top")
    a1.set_xlim(0, mi.T)
    a1.set_ylim(100, 162)
    a1.set_ylabel("압력 (mmHg)")
    a1.set_xlabel("시간 t (s)")
    a1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=FS - 1, ncol=3, borderaxespad=0.2)

    a2 = fig.add_subplot(gs[1, 1])
    a2.set_title("(c) 0D 모델 유량: 입구 유량 = 원위 저항 유량 + 커패시터 유량", pad=30)
    a2.axhline(0, color=AXIS, lw=0.9)
    a2.plot(t, Q, color=BLUE, label="입구 Q")
    a2.plot(t, Qd, color=ORANGE, label="$R_d$ 통과 ($P_C/R_d$)")
    a2.plot(t, Qc, color=AQUA, label="커패시터 ($C\\,dP_C/dt$)")
    a2.set_xlim(0, mi.T)
    a2.set_ylabel("유량 (mm$^3$/s)")
    a2.set_xlabel("시간 t (s)")
    a2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=FS - 1, ncol=3, borderaxespad=0.2)
    k = int(np.argmax(Qc))
    a2.annotate("수축기 유입의 대부분이 C에 저장", xy=(t[k], Qc[k]), xytext=(t[k] + 0.03, Qc[k] + 60),
                fontsize=FS - 1, arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9))
    a2.text(0.115, Qd.max() + 40, f"$R_d$ 통과 {Qd.min():.0f}–{Qd.max():.0f}: 거의 일정", fontsize=FS - 1)
    fig.savefig(os.path.join(out, "fig3_outlet_rcr.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def box(ax, x, y, w, h, title, body, fc="white", ec=AXIS, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + 0.015, y + h - 0.014, title, ha="left", va="top", fontsize=FS, weight="bold")
    if body:
        ax.text(x + 0.015, y + h - 0.05, body, ha="left", va="top", fontsize=FS - 1.2, linespacing=1.38)


def arrow(ax, x0, y0, x1, y1, color=TXT2, rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, mutation_scale=11,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def fig_prestrain(out):
    fig = plt.figure(figsize=(14.5, 9.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[0.7, 1.0], hspace=0.3, wspace=0.18)

    ax = fig.add_subplot(gs[:, 0])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.012, 1)
    ax.set_title("(a) 수행 순서", pad=2)
    W, XA = 0.96, 0.9                       # box width, x of the connecting arrows
    box(ax, 0.02, 0.86, W, 0.13, "① 준비 (1_prestrain/solver.xml)",
        "벽 mesh = 영상 형상 = 109 mmHg에서 평형인 형상으로 본다\n"
        "벽 내면 압력 14532.1 Pa를 첫 step부터 전부 (고정 하중, follower 아님)\n"
        "끝면 고리 구속은 FSI와 같음. 시작 F0 = I (Prestrain_file_path 없음)")
    arrow(ax, XA, 0.855, XA, 0.83)
    box(ax, 0.02, 0.455, W, 0.37, "② Step A 실행: struct 단독, <Prestrain> true",
        "15 step, step당 Newton 최대 3회, 허용오차 1e-10, 선형해법 fsils GMRES 1e-6 (64 rank)",
        fc="#f7f9fc", ec=BLUE, lw=1.3)
    lw_, xs = 0.27, [0.05, 0.36, 0.67]
    for x, t_, b in zip(xs, ["평형 풀기", "F0에 합치기", "상태 되돌리기"],
                        ["K Δu = -R(F0)\nmesh 형상은 고정\n(형상 갱신 없음)",
                         "F0 ← (I + ∇u) F0\n가우스점마다\n(hex 8점)",
                         "u = v = a = 0\n다음 반복은 같은\nmesh에서 시작"]):
        box(ax, x, 0.565, lw_, 0.165, t_, b)
    for k in range(2):
        arrow(ax, xs[k] + lw_, 0.6475, xs[k + 1], 0.6475)
    arrow(ax, xs[2] + lw_ / 2, 0.559, xs[0] + lw_ / 2, 0.559, rad=-0.14)
    ax.text(0.5, 0.474, "Newton 반복마다 되풀이 (Integrator.cpp: compose 뒤 An = Yn = Dn = 0)",
            ha="center", va="center", fontsize=FS - 1.5, color=TXT2)
    arrow(ax, XA, 0.45, XA, 0.425)
    box(ax, 0.02, 0.315, W, 0.105, "③ 결과 (1_prestrain/64-procs/)",
        "result_015.vtu: 요소 데이터 Prestrain_F_g0 … g7 (적분점별 F0)\n"
        "prestrain_residual.csv: step마다 첫 반복의 잔차 힘 (수렴 확인용)")
    arrow(ax, XA, 0.31, XA, 0.285)
    box(ax, 0.02, 0.18, W, 0.1, "④ 복사 (스크립트 없이 직접)",
        "cd 1_prestrain && cp 64-procs/result_015.vtu prestrain.vtu\n"
        "64-procs 안에 두면 Step B가 못 찾음 (B_cm 첫 실행 오류)", ec=ORANGE, lw=1.3)
    arrow(ax, XA, 0.175, XA, 0.15)
    box(ax, 0.02, 0.0, W, 0.145, "⑤ Step B (2_fsi) 시작",
        "Prestrain_file_path: ../1_prestrain/prestrain.vtu → 벽 응력 = σ(F0)\n"
        "유체 초기 압력 14532.1 Pa = Step A 하중과 같음 → 변위 0, 109 mmHg 평형에서 출발\n"
        "확인: FSI step 1–5 벽 변위 수 µm 이하, 수축기 최고점 약 40 µm")

    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(b) MULF가 구하는 것: mesh 형상의 prestrain F0", pad=2)
    cx, rads = [0.1, 0.45, 0.86], [0.05, 0.068, 0.082]
    labs = ["응력 없는 형상", "mesh 형상", "FSI 중 형상"]
    subs = ["구하지 않음\n(형상을 모름)", "= 영상 형상\n109 mmHg 평형", "수축기 등\n변위 u"]
    th = np.linspace(0, 2 * np.pi, 200)
    for x, r, l, s in zip(cx, rads, labs, subs):
        first = l == labs[0]
        for rr in (r, r + 0.028):
            ax.plot(x + rr * np.cos(th), 0.64 + rr * np.sin(th) * 1.6, color=TXT2 if first else BLUE,
                    lw=1.6, ls="--" if first else "-")
        ax.text(x, 0.36, l, ha="center", va="top", fontsize=FS, weight="bold")
        ax.text(x, 0.26, s, ha="center", va="top", fontsize=FS - 1, color=TXT2, linespacing=1.3)
    arrow(ax, cx[0] + 0.09, 0.64, cx[1] - 0.105, 0.64)
    ax.text(0.5 * (cx[0] + cx[1]), 0.68, "F0", ha="center", va="bottom", fontsize=FS + 0.5, weight="bold")
    arrow(ax, cx[1] + 0.105, 0.64, cx[2] - 0.12, 0.64)
    ax.text(0.5 * (cx[1] + cx[2]), 0.68, "F = (I+∇u) F0", ha="center", va="bottom", fontsize=FS - 0.5, weight="bold")
    ax.text(0.5, 0.0, "응력 없는 형상을 구하는 대신, mesh 형상에서 109 mmHg를 견디는 변형 F0를 직접 구한다",
            ha="center", va="bottom", fontsize=FS - 1, color=TXT2)

    ax = fig.add_subplot(gs[1, 1])
    ax.set_title("(c) A_host Step A 수렴 (클러스터 로그, Newton 반복마다 Ri/R0)", pad=6)
    vals, starts = [], []
    for s in STEP_A_LOG:
        starts.append(len(vals) + 1)
        vals += s
    it = np.arange(1, len(vals) + 1)
    for k in range(3):
        a, b = starts[k] - 0.5, starts[k] + len(STEP_A_LOG[k]) - 0.5
        if k % 2 == 0:
            ax.axvspan(a, b, color=BAND, lw=0)
        ax.text(0.5 * (a + b), 30, f"step {k + 1}", ha="center", va="bottom", fontsize=FS - 1)
    ax.text(0.5 * (starts[3] - 0.5 + len(vals) + 0.5), 30, "step 4–15", ha="center", va="bottom", fontsize=FS - 1)
    ax.axhline(1e-10, color=TXT2, lw=1.0, ls=(0, (4, 3)))
    ax.text(len(vals) + 0.4, 1.6e-10, "허용오차 1e-10", ha="right", va="bottom", fontsize=FS - 1, color=TXT2)
    ax.semilogy(it, vals, "-o", color=BLUE, ms=6, mfc=BLUE, mec="white", mew=1.0)
    for xy, xyt, t_ in (((3, 1.2e-2), (3.6, 2e-2), "상한 3회에서 끝 (1.2×10$^{-2}$)"),
                        ((6, 1.0e-9), (6.6, 1e-7), "상한 3회 (1.0×10$^{-9}$)"),
                        ((7, 3.73e-15), (7.6, 1e-12), "첫 반복에 3.7×10$^{-15}$ → 수렴")):
        ax.annotate(t_, xy=xy, xytext=xyt, fontsize=FS - 1, arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.9))
    ax.text(13.3, 1.4e-14, "더 풀 것 없음 (선형 반복 0회)", ha="center", va="bottom", fontsize=FS - 1, color=TXT2)
    ax.set_xlim(0.5, len(vals) + 0.5)
    ax.set_ylim(1e-16, 3e2)
    ax.set_xticks(it)
    ax.set_yticks([10.0 ** e for e in range(-16, 3, 2)])
    ax.yaxis.set_major_formatter(FuncFormatter(pow10))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Newton 반복 (누적)")
    ax.set_ylabel("Ri/R0 (첫 잔차 대비)")
    ax.grid(axis="x", visible=False)
    ax.text(0.0, -0.16, "R0 = step 1 첫 반복의 잔차. 로그의 's'는 저장 step 표시이고 수렴 표시가 아니다.\n"
            "step 1에서 반복 2의 잔차가 한 번 커진 뒤(2.07) 줄었다",
            transform=ax.transAxes, fontsize=FS - 1.5, color=TXT2, va="top", linespacing=1.4)
    fig.savefig(os.path.join(out, "fig4_prestrain_mulf.png"))
    plt.close(fig)


# ---------------------------------------------------------------- slide deck assets
def deck_assets(out, rcr, t0):
    fig, ax = plt.subplots(figsize=(14, 3.6))
    draw_schematic(ax)
    fig.savefig(os.path.join(out, "deck_geometry.png"), dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    draw_ring(ax, fs=FS + 2.5, footnote=False)
    fig.savefig(os.path.join(out, "deck_ring.png"), dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.4, 7.6)
    ax.set_ylim(-2.1, 1.2)
    ax.add_patch(Rectangle((-1.3, -0.45), 1.3, 0.9, fc=LUMEN, ec=AXIS, lw=0.8))
    ax.text(-0.65, 0, "출구\n면", ha="center", va="center", fontsize=FS)
    ax.annotate("", xy=(0.55, 0.62), xytext=(-0.25, 0.62), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.2))
    ax.text(0.15, 0.75, "Q", ha="center", va="bottom", fontsize=FS + 1, color=TXT2)
    rcr_circuit(ax, 0.0, 0.0, s=1.1, fs=FS + 1)
    fig.savefig(os.path.join(out, "deck_rcr.png"), dpi=220)
    plt.close(fig)

    t, Q = read_inflow()
    tz, Qz, X, Pout, Pg, Qd, Qc = zero_d_curves(rcr, t0)
    sl = slice(0, None, 20)
    data = {
        "inflow": {"t": np.round(t, 6).tolist(), "Q": np.round(Q, 2).tolist()},
        "zero_d": {"t": np.round(tz[sl], 6).tolist(),
                   "Pg": np.round(Pg[sl] / MMHG, 2).tolist(), "Pout": np.round(Pout[sl] / MMHG, 2).tolist(),
                   "PC": np.round(X[sl] / MMHG, 2).tolist(),
                   "Q": np.round(Qz[sl], 2).tolist(), "Qd": np.round(Qd[sl], 2).tolist(),
                   "Qc": np.round(Qc[sl], 2).tolist()},
        "step_a": STEP_A_LOG,
    }
    with open(os.path.join(out, "deck_data.json"), "w") as f:
        json.dump(data, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--font", default=None)
    ap.add_argument("--deck", default=None, help="folder for the slide-deck pictures and data")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    setup_font(a.font)
    style()
    Rp, Rd, C = mi.fit_rcr()
    t, Q, X, Pout, Pg = mi.zero_d(Rp, Rd, C)
    t0 = t[int(np.argmin(Pg))]
    fig_geometry(a.outdir)
    fig_inflow(a.outdir, t0)
    fig_rcr(a.outdir, (Rp, Rd, C), t0)
    fig_prestrain(a.outdir)
    if a.deck:
        os.makedirs(a.deck, exist_ok=True)
        deck_assets(a.deck, (Rp, Rd, C), t0)


if __name__ == "__main__":
    main()

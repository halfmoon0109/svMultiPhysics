#!/usr/bin/env python3
"""Structured hex mesh of a full-cylinder vessel (lumen + wall) for svMultiPhysics FSI.

Geometry arguments are in cm; the files are written in mm (--units mm, default, the unit
system of the existing step 0/1 inputs: mm-g-s) or cm (--units cm).  Axis = z.  Host and graft have the same wall thickness and the same
inner radius, so the junctions are pure material interfaces (no geometric step).

Axial layout (z increasing, flow direction):
    inlet extension | host-proximal | graft | host-distal | outlet extension
The extensions are host material and are meant to be left out of the analysis; they move
the inlet clamp (inlet velocity BC holds the wall ring at z = 0) and the outlet away from
the junctions.

Solid DOMAIN_ID: 1 = host proximal (incl. inlet extension), 2 = graft,
                 3 = host distal (incl. outlet extension).
Faces (names follow the existing step 0/1 inputs)
  fluid: inlet, outlet, lumen
  solid: lumen (inner wall, = fluid lumen node for node), outer, and each wall end split in
         three parts so that rigid-body motion is removed without blocking radial expansion:
         end_in_fixy / end_out_fixy : end-ring faces touching theta = 0 and 180 deg (fix uy, uz)
         end_in_fixx / end_out_fixx : end-ring faces touching theta = 90 and 270 deg (fix ux, uz)
         end_in / end_out           : the rest of the end ring (fix uz)
Also written: solid/domain_id.dat (one DOMAIN_ID per element, for Domain_file_path).

usage: make_mesh.py OUTDIR [--units mm] [--ntheta 40] [--hz 0.0025] [--nwall 6] [--dw 0.0003] [--level 1.0] [--dry]
"""
import argparse
import json
import os
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--R", type=float, default=0.065)       # inner radius (cm)
ap.add_argument("--h", type=float, default=0.010)       # wall thickness, host = graft (cm)
ap.add_argument("--Lin", type=float, default=0.15)      # inlet extension
ap.add_argument("--Lh", type=float, default=0.5)        # host segment
ap.add_argument("--Lg", type=float, default=0.5)        # graft
ap.add_argument("--Lout", type=float, default=0.10)     # outlet extension
ap.add_argument("--ntheta", type=int, default=40)       # circumferential elements (multiple of 8)
ap.add_argument("--nwall", type=int, default=6)         # elements through the wall
ap.add_argument("--hz", type=float, default=0.0025)     # axial size within +-dfine of a junction
ap.add_argument("--hzmax", type=float, default=0.015)   # axial size far from junctions
ap.add_argument("--dfine", type=float, default=0.10)    # half-width of the fine zone (cm)
ap.add_argument("--grow", type=float, default=0.10)     # d(size)/dz outside the fine zone
ap.add_argument("--dw", type=float, default=0.0003)     # first fluid layer at the wall (cm)
ap.add_argument("--nbl", type=int, default=12)          # graded fluid layers r1 -> R
ap.add_argument("--level", type=float, default=1.0)     # uniform refinement factor (D4 study)
ap.add_argument("--dry", action="store_true")             # print sizes only
ap.add_argument("--units", choices=["mm", "cm"], default="mm")
a = ap.parse_args()

f = a.level
R, h = a.R, a.h
NT = int(round(a.ntheta * f / 8)) * 8
n = NT // 8                                   # elements per 45 deg
NW = int(round(a.nwall * f))
NBL = int(round(a.nbl * f))
M1 = max(2, int(round(3 * f)))                # transition layers square -> circle r1
z0 = a.Lin
zj = [z0 + a.Lh, z0 + a.Lh + a.Lg]
L = z0 + 2 * a.Lh + a.Lg + a.Lout


# ------------------------------------------------------------------ axial nodes
def zsize(z):
    d = min(abs(z - zj[0]), abs(z - zj[1]))
    return min(a.hzmax, a.hz + a.grow * max(0.0, d - a.dfine)) / f


def znodes():
    out = [0.0]
    for za, zb in zip([0.0, zj[0], zj[1]], [zj[0], zj[1], L]):   # junction planes are nodes
        zz = np.linspace(za, zb, 20001)
        g = 1.0 / np.vectorize(zsize)(zz)
        s = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(zz))])
        N = int(np.ceil(s[-1]))
        out += list(np.interp(np.arange(1, N + 1) * s[-1] / N, s, zz))
    return np.array(out)


SCALE = 10.0 if a.units == "mm" else 1.0
Z = znodes()
NZ = len(Z)
zc = 0.5 * (Z[1:] + Z[:-1])
seg = np.where(zc < zj[0], 1, np.where(zc < zj[1], 2, 3))
theta = 2 * np.pi * np.arange(NT) / NT


class Mesh:
    def __init__(self):
        self.pts, self.ids, self.cells, self.dom = [], {}, [], []

    def node(self, key, xyz):
        if key not in self.ids:
            self.ids[key] = len(self.pts)
            self.pts.append(xyz)
        return self.ids[key]


# ------------------------------------------------------------------ solid
def build_solid():
    m = Mesh()
    rr = R + h * np.arange(NW + 1) / NW
    for e in range(NZ - 1):
        for k in range(NT):
            for l in range(NW):
                c = []
                for kz in (e, e + 1):
                    for kk, ll in ((k, l), (k, l + 1), (k + 1, l + 1), (k + 1, l)):
                        kk %= NT
                        r = rr[ll]
                        c.append(m.node((kk, ll, kz), (r * np.cos(theta[kk]), r * np.sin(theta[kk]), Z[kz])))
                m.cells.append(c)
                m.dom.append(int(seg[e]))
    return m


# ------------------------------------------------------------------ fluid (O-grid)
def bl_radii():
    """r1 -> R in NBL graded layers, last (wall) layer = dw."""
    r1 = 0.72 * R
    lo, hi = 0.3, 1.0
    for _ in range(200):                       # ratio q of successive layers toward the wall
        q = 0.5 * (lo + hi)
        w = q ** np.arange(NBL)
        if (R - r1) * w[-1] / w.sum() > a.dw:
            hi = q
        else:
            lo = q
    w = q ** np.arange(NBL)
    return r1 + (R - r1) * np.concatenate([[0], np.cumsum(w) / w.sum()]), q


RR, QBL = bl_radii()


def build_fluid():
    m = Mesh()
    asq = 0.40 * R

    def sq_ij(k):
        # square-boundary index for angular index k (k = 0 at theta = 0, counter-clockwise)
        s, t = ((k + n) // (2 * n)) % 4, (k + n) % (2 * n) - n
        return [(n, t), (-t, n), (-n, -t), (t, -n)][s]

    def sqxy(i, j):
        A, B = max(abs(i), abs(j)) / n, min(abs(i), abs(j)) / n
        fb = 1 + 0.12 * (1 - B * B) * A * A          # slightly bulged square
        return asq * i / n * fb, asq * j / n * fb

    def ring_xy(k, l):
        if l >= M1:
            r = RR[l - M1]
            return r * np.cos(theta[k]), r * np.sin(theta[k])
        x0, y0 = sqxy(*sq_ij(k))
        x1, y1 = RR[0] * np.cos(theta[k]), RR[0] * np.sin(theta[k])
        t = l / M1
        return (1 - t) * x0 + t * x1, (1 - t) * y0 + t * y1

    def nid(kind, p, q, kz):
        if kind == "r":
            p %= NT
            if q == 0:
                kind, (p, q) = "s", sq_ij(p)
        x, y = sqxy(p, q) if kind == "s" else ring_xy(p, q)
        return m.node((kind, p, q, kz), (x, y, Z[kz]))

    for e in range(NZ - 1):
        for i in range(-n, n):
            for j in range(-n, n):
                m.cells.append([nid("s", ii, jj, kz) for kz in (e, e + 1)
                                for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))])
                m.dom.append(0)
        for k in range(NT):
            for l in range(M1 + NBL):
                m.cells.append([nid("r", kk, ll, kz) for kz in (e, e + 1)
                                for kk, ll in ((k, l), (k, l + 1), (k + 1, l + 1), (k + 1, l))])
                m.dom.append(0)
    return m


# ------------------------------------------------------------------ output
HEXF = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def iarr(name, x):
    v = numpy_to_vtk(np.asarray(x, dtype=np.int32), deep=True)
    v.SetName(name)
    return v


def quality(P, C):
    """Scaled Jacobian at the 8 corners (1 = perfect, <= 0 = inverted) and max edge ratio."""
    corners = [(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7),
               (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3)]
    sj = np.full(len(C), np.inf)
    for c0, c1, c2, c3 in corners:
        e1, e2, e3 = (P[C[:, c]] - P[C[:, c0]] for c in (c1, c2, c3))
        det = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
        nrm = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(e3, axis=1)
        sj = np.minimum(sj, det / nrm)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    le = np.stack([np.linalg.norm(P[C[:, i]] - P[C[:, j]], axis=1) for i, j in edges], 1)
    return sj, le.max(1) / le.min(1)


def end_group(X, base):
    """Split an end ring face by the angular position of its nodes."""
    th = np.degrees(np.arctan2(X[:, 1], X[:, 0])) % 360
    near = lambda t0: np.any(np.minimum(abs(th - t0), 360 - abs(th - t0)) < 1e-6)
    if near(0) or near(180):
        return base + "_fixy"
    if near(90) or near(270):
        return base + "_fixx"
    return base


def write(m, d, kind):
    os.makedirs(os.path.join(d, "mesh-surfaces"), exist_ok=True)
    P = np.array(m.pts)
    C = np.array(m.cells, dtype=np.int64)
    sj, ar = quality(P, C)
    assert sj.min() > 0, "inverted hex"
    ug = vtk.vtkUnstructuredGrid()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(P * SCALE, deep=True))
    ug.SetPoints(vp)
    conn = np.hstack([np.full((len(C), 1), 8, dtype=np.int64), C]).ravel()
    ca = vtk.vtkCellArray()
    ca.ImportLegacyFormat(numpy_to_vtkIdTypeArray(conn, deep=True))
    ug.SetCells(vtk.VTK_HEXAHEDRON, ca)
    ug.GetPointData().AddArray(iarr("GlobalNodeID", np.arange(1, len(P) + 1)))
    ug.GetCellData().AddArray(iarr("GlobalElementID", np.arange(1, len(C) + 1)))
    if kind == "solid":
        ug.GetCellData().AddArray(iarr("DOMAIN_ID", m.dom))
        np.savetxt(os.path.join(d, "domain_id.dat"), np.asarray(m.dom, dtype=int), fmt="%d")
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(os.path.join(d, "mesh-complete.mesh.vtu"))
    w.SetInputData(ug)
    w.SetDataModeToBinary()                  # inline binary: readable by the solver's VTK
    w.Write()

    faces = {}
    for e, c in enumerate(C):
        for fc in HEXF:
            q = tuple(c[i] for i in fc)
            faces.setdefault(tuple(sorted(q)), []).append((e, q))
    groups, tol = {}, 1e-9
    for lst in faces.values():
        if len(lst) != 1:
            continue
        e, q = lst[0]
        X = P[list(q)]
        r = np.hypot(X[:, 0], X[:, 1])
        if np.all(abs(X[:, 2]) < tol):
            g = "inlet" if kind == "fluid" else end_group(X, "end_in")
        elif np.all(abs(X[:, 2] - L) < tol):
            g = "outlet" if kind == "fluid" else end_group(X, "end_out")
        elif np.all(abs(r - R) < 1e-7):
            g = "lumen"
        else:
            g = "outer"
        groups.setdefault(g, []).append((e, q))
    for g, lst in groups.items():
        nodes = sorted({i for _, q in lst for i in q})
        loc = {gi: li for li, gi in enumerate(nodes)}
        pd = vtk.vtkPolyData()
        vp = vtk.vtkPoints()
        vp.SetData(numpy_to_vtk(P[nodes] * SCALE, deep=True))
        pd.SetPoints(vp)
        ca = vtk.vtkCellArray()
        for _, q in lst:
            ca.InsertNextCell(4, [loc[i] for i in q])
        pd.SetPolys(ca)
        pd.GetPointData().AddArray(iarr("GlobalNodeID", np.array(nodes) + 1))
        pd.GetCellData().AddArray(iarr("GlobalElementID", np.array([e for e, _ in lst]) + 1))
        w = vtk.vtkXMLPolyDataWriter()
        w.SetFileName(os.path.join(d, "mesh-surfaces", g + ".vtp"))
        w.SetInputData(pd)
        w.SetDataModeToBinary()
        w.Write()
    info = dict(nodes=len(P), hex=len(C), faces={g: len(l) for g, l in groups.items()},
                min_scaled_jacobian=float(sj.min()), max_edge_ratio=float(ar.max()))
    print(f"{kind}: {info}")
    return info


print(f"NZ={NZ} (dz min/max {np.diff(Z).min()*1e4:.0f}/{np.diff(Z).max()*1e4:.0f} um)  NT={NT}  "
      f"wall layers={NW} ({h/NW*1e4:.1f} um)  fluid BL={NBL} (first {(RR[-1]-RR[-2])*1e4:.2f} um, ratio {QBL:.3f})")
if a.dry:
    nf, ns = (NZ - 1) * (4 * n * n + NT * (M1 + NBL)), (NZ - 1) * NT * NW
    print(f"level {f}: fluid hex {nf}, solid hex {ns}, total {nf + ns}")
    raise SystemExit
info = dict(args=vars(a), units=a.units, NZ=NZ, NT=NT, NW=NW, NBL=NBL, L_cm=L, junctions_cm=zj,
            solid=write(build_solid(), os.path.join(a.outdir, "solid"), "solid"),
            fluid=write(build_fluid(), os.path.join(a.outdir, "fluid"), "fluid"))
json.dump(info, open(os.path.join(a.outdir, "mesh_info.json"), "w"), indent=1)

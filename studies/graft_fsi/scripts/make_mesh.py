#!/usr/bin/env python3
"""Structured hex mesh of a quarter-cylinder vessel (lumen + wall) for svMultiPhysics.

Units: CGS (cm).  Axis = z, symmetry planes x=0 and y=0.
Segments along z: host-proximal [0,Lh] / graft [Lh,Lh+Lg] / host-distal [Lh+Lg, 2Lh+Lg].
Solid DOMAIN_ID: 1 = host-proximal, 2 = graft, 3 = host-distal, 4 = suture ring (optional).

usage: make_mesh.py OUTDIR [--hg 0.015] [--ring 0.0] [--refine 1]
"""
import argparse
import os
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--R", type=float, default=0.065)      # inner radius
ap.add_argument("--hh", type=float, default=0.010)     # host wall thickness
ap.add_argument("--hg", type=float, default=0.015)     # graft wall thickness
ap.add_argument("--Lh", type=float, default=0.5)
ap.add_argument("--Lg", type=float, default=0.5)
ap.add_argument("--ring", type=float, default=0.0)     # suture ring total width (cm), 0 = none
ap.add_argument("--refine", type=float, default=1.0)   # >1 = finer everywhere
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--solid_only", action="store_true")
a = ap.parse_args()

R, rf = a.R, a.refine
n = int(round(a.n * rf))      # half the number of circumferential elements over 90 deg
dr = 0.0025 / rf                  # wall radial element size (25 um)
nl_h = int(round(a.hh / dr))
nl_g = int(round(a.hg / dr))
hmin, hmax, grow, dfine = 0.004 / rf, 0.02 / rf, 0.15, 0.1
zj = [a.Lh, a.Lh + a.Lg]
L = 2 * a.Lh + a.Lg


def zsize(z):
    d = min(abs(z - zj[0]), abs(z - zj[1]))
    return min(hmax, hmin + grow * max(0.0, d - dfine))


def znodes():
    out = [0.0]
    for z0, z1 in zip([0.0, zj[0], zj[1]], [zj[0], zj[1], L]):
        zz = np.linspace(z0, z1, 4001)
        s = np.concatenate([[0], np.cumsum(0.5 * (1 / np.vectorize(zsize)(zz[1:]) + 1 / np.vectorize(zsize)(zz[:-1])) * np.diff(zz))])
        N = int(np.ceil(s[-1]))
        out += list(np.interp(np.arange(1, N + 1) * s[-1] / N, s, zz))
    return np.array(out)


Z = znodes()
nz = len(Z)
zc = 0.5 * (Z[1:] + Z[:-1])
seg = np.where(zc < zj[0], 1, np.where(zc < zj[1], 2, 3))          # per axial interval
theta = np.linspace(0, np.pi / 2, 2 * n + 1)


class Mesh:
    def __init__(self):
        self.pts, self.ids, self.cells, self.dom = [], {}, [], []

    def node(self, key, xyz):
        if key not in self.ids:
            self.ids[key] = len(self.pts)
            self.pts.append(xyz)
        return self.ids[key]


# ---------------------------------------------------------------- solid
def build_solid():
    m = Mesh()
    for e in range(nz - 1):
        nl = nl_g if seg[e] == 2 else nl_h
        dom = seg[e]
        if a.ring > 0 and min(abs(zc[e] - zj[0]), abs(zc[e] - zj[1])) < 0.5 * a.ring:
            dom = 4
        for k in range(2 * n):
            for l in range(nl):
                c = []
                for kz in (e, e + 1):
                    for (kk, ll) in ((k, l), (k, l + 1), (k + 1, l + 1), (k + 1, l)):
                        r = R + ll * dr
                        c.append(m.node((kk, ll, kz), (r * np.cos(theta[kk]), r * np.sin(theta[kk]), Z[kz])))
                m.cells.append(c)
                m.dom.append(dom)
    return m


# ---------------------------------------------------------------- fluid
def build_fluid():
    m = Mesh()
    asq = 0.40 * R                     # half-size of the core square
    r1 = 0.72 * R                      # start of the concentric boundary-layer block
    m1 = int(round(3 * rf))            # transition layers (square -> circle r1)
    m2 = int(round(9 * rf))            # concentric layers r1 -> R, graded to the wall
    q = 0.82 ** (1 / rf)               # geometric ratio toward the wall
    w = q ** np.arange(m2)
    rr = r1 + (R - r1) * np.concatenate([[0], np.cumsum(w) / w.sum()])
    # boundary of the core square, k = 0..2n
    sq = [(n, j) for j in range(n + 1)] + [(i, n) for i in range(n - 1, -1, -1)]

    def sqxy(i, j):
        # slightly bulged square for better element quality
        x, y = asq * i / n, asq * j / n
        f = 1 + 0.12 * (1 - max(i, j) / n * 0 - (min(i, j) / n) ** 2) * (max(i, j) / n) ** 2
        return x * f, y * f

    def ring_xy(k, l):
        # l = 0 on the square boundary, l = m1 on circle r1, l = m1 + m2 on the wall
        if l >= m1:
            r = rr[l - m1]
            return r * np.cos(theta[k]), r * np.sin(theta[k])
        x0, y0 = sqxy(*sq[k])
        x1, y1 = r1 * np.cos(theta[k]), r1 * np.sin(theta[k])
        t = l / m1
        return (1 - t) * x0 + t * x1, (1 - t) * y0 + t * y1

    def nid(kind, p, q_, kz):
        if kind == "r" and q_ == 0:
            kind, (p, q_) = "s", sq[p]
        if kind == "s":
            x, y = sqxy(p, q_)
        else:
            x, y = ring_xy(p, q_)
        return m.node((kind, p, q_, kz), (x, y, Z[kz]))

    for e in range(nz - 1):
        for i in range(n):
            for j in range(n):
                c = [nid("s", ii, jj, kz) for kz in (e, e + 1) for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                m.cells.append(c)
                m.dom.append(0)
        for k in range(2 * n):
            for l in range(m1 + m2):
                c = [nid("r", kk, ll, kz) for kz in (e, e + 1) for (kk, ll) in ((k, l), (k, l + 1), (k + 1, l + 1), (k + 1, l))]
                m.cells.append(c)
                m.dom.append(0)
    return m


# ---------------------------------------------------------------- output
HEXF = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def write(m, d, wallname):
    os.makedirs(os.path.join(d, "mesh-surfaces"), exist_ok=True)
    P = np.array(m.pts)
    C = np.array(m.cells, dtype=np.int64)
    # volume check
    v = np.einsum("ij,ij->i", np.cross(P[C[:, 1]] - P[C[:, 0]], P[C[:, 3]] - P[C[:, 0]]), P[C[:, 4]] - P[C[:, 0]])
    assert (v > 0).all(), "inverted hex"
    ug = vtk.vtkUnstructuredGrid()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(P, deep=True))
    ug.SetPoints(vp)
    conn = np.hstack([np.full((len(C), 1), 8, dtype=np.int64), C]).ravel()
    ca = vtk.vtkCellArray()
    ca.SetCells(len(C), numpy_to_vtkIdTypeArray(conn, deep=True))
    ug.SetCells(vtk.VTK_HEXAHEDRON, ca)

    def arr(name, x):
        v_ = numpy_to_vtk(np.asarray(x, dtype=np.int32), deep=True)
        v_.SetName(name)
        return v_

    ug.GetPointData().AddArray(arr("GlobalNodeID", np.arange(1, len(P) + 1)))
    ug.GetCellData().AddArray(arr("GlobalElementID", np.arange(1, len(C) + 1)))
    ug.GetCellData().AddArray(arr("DOMAIN_ID", m.dom))
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(os.path.join(d, "mesh-complete.mesh.vtu"))
    w.SetInputData(ug)
    w.SetDataModeToBinary()
    w.Write()

    # boundary faces
    faces = {}
    for e, c in enumerate(C):
        for f in HEXF:
            q = tuple(c[i] for i in f)
            faces.setdefault(tuple(sorted(q)), []).append((e, q))
    groups = {}
    tol = 1e-7
    for key, lst in faces.items():
        if len(lst) != 1:
            continue
        e, q = lst[0]
        X = P[list(q)]
        r = np.hypot(X[:, 0], X[:, 1])
        if np.all(abs(X[:, 2]) < tol):
            g = "start"
        elif np.all(abs(X[:, 2] - L) < tol):
            g = "end"
        elif np.all(abs(X[:, 0]) < tol):
            g = "symx"
        elif np.all(abs(X[:, 1]) < tol):
            g = "symy"
        elif np.all(abs(r - R) < tol):
            g = wallname
        else:
            g = "outside"
        groups.setdefault(g, []).append((e, q))
    for g, lst in groups.items():
        nodes = sorted({i for _, q in lst for i in q})
        loc = {gi: li for li, gi in enumerate(nodes)}
        pd = vtk.vtkPolyData()
        vp = vtk.vtkPoints()
        vp.SetData(numpy_to_vtk(P[nodes], deep=True))
        pd.SetPoints(vp)
        ca = vtk.vtkCellArray()
        for _, q in lst:
            ca.InsertNextCell(4, [loc[i] for i in q])
        pd.SetPolys(ca)
        pd.GetPointData().AddArray(arr("GlobalNodeID", np.array(nodes) + 1))
        pd.GetCellData().AddArray(arr("GlobalElementID", np.array([e for e, _ in lst]) + 1))
        w = vtk.vtkXMLPolyDataWriter()
        w.SetFileName(os.path.join(d, "mesh-surfaces", g + ".vtp"))
        w.SetInputData(pd)
        w.SetDataModeToBinary()
        w.Write()
    print(f"{d}: {len(P)} nodes, {len(C)} hex, faces: " + ", ".join(f"{g}={len(l)}" for g, l in groups.items()))


print(f"nz={nz}  circumferential elems={2*n}  wall layers host/graft={nl_h}/{nl_g}  dz min/max={np.diff(Z).min():.4f}/{np.diff(Z).max():.4f}")
write(build_solid(), os.path.join(a.outdir, "solid"), "interface")
if not a.solid_only:
    write(build_fluid(), os.path.join(a.outdir, "fluid"), "interface")

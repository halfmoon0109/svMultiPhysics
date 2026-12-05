#!/usr/bin/env python3
"""Build the prestress load: Traction = p(x) * e_r on the solid inner wall, p from a rigid-wall fluid result.
usage: make_traction.py RIGID_RESULT.vtu SOLID_INTERFACE.vtp OUT.vtp"""
import sys
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
import vtuio

d = vtuio.read(sys.argv[1])
X, p = d["X"], d["Pressure"]
r = np.hypot(X[:, 0], X[:, 1])
w = r > r.max() * (1 - 1e-6)
zs, ps = X[w, 2], p[w]
o = np.argsort(zs)
zu, inv = np.unique(np.round(zs[o], 8), return_inverse=True)
pu = np.bincount(inv, ps[o]) / np.bincount(inv)
rd = vtk.vtkXMLPolyDataReader(); rd.SetFileName(sys.argv[2]); rd.Update()
pd = rd.GetOutput()
P = vtk_to_numpy(pd.GetPoints().GetData())
pw = np.interp(P[:, 2], zu, pu)
rr = np.hypot(P[:, 0], P[:, 1])
T = np.c_[pw * P[:, 0] / rr, pw * P[:, 1] / rr, 0 * pw]
a = numpy_to_vtk(T, deep=True); a.SetName("Traction"); pd.GetPointData().AddArray(a)
w_ = vtk.vtkXMLPolyDataWriter(); w_.SetFileName(sys.argv[3]); w_.SetInputData(pd); w_.SetDataModeToBinary(); w_.Write()
print(f"wall pressure: inlet {pu[0]/1333.22:.3f} mmHg, outlet {pu[-1]/1333.22:.3f} mmHg")

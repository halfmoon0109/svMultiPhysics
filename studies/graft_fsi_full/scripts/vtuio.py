"""Small helpers to read svMultiPhysics VTU results."""
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def read(fn, conn=False):
    r = vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(fn)
    r.Update()
    g = r.GetOutput()
    out = {"X": vtk_to_numpy(g.GetPoints().GetData()).copy()}
    if conn:
        c = vtk_to_numpy(g.GetCells().GetConnectivityArray())
        out["conn"] = c.reshape(g.GetNumberOfCells(), -1).copy()
    pd = g.GetPointData()
    for i in range(pd.GetNumberOfArrays()):
        out[pd.GetArrayName(i)] = vtk_to_numpy(pd.GetArray(i)).copy()
    cd = g.GetCellData()
    for i in range(cd.GetNumberOfArrays()):
        out["cell:" + cd.GetArrayName(i)] = vtk_to_numpy(cd.GetArray(i)).copy()
    return out


def line(d, r, tol=2e-5, plane="y"):
    """Indices of nodes on the meridian line (plane y=0 or x=0) at reference radius r, sorted by z."""
    X = d["X"]
    a, b = (X[:, 1], X[:, 0]) if plane == "y" else (X[:, 0], X[:, 1])
    idx = np.where((abs(a) < tol) & (abs(b - r) < tol))[0]
    return idx[np.argsort(X[idx, 2])]


def sym6(s):
    """svMultiPhysics 6-component order: xx yy zz xy yz zx."""
    return dict(xx=s[:, 0], yy=s[:, 1], zz=s[:, 2], xy=s[:, 3], yz=s[:, 4], zx=s[:, 5])

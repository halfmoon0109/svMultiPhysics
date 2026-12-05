#!/usr/bin/env python3
"""Re-write a solver result VTU in inline-binary format so that the solver can read it back
(prestress / initial-condition input).  usage: resave.py IN.vtu OUT.vtu"""
import sys
import vtk
r = vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(sys.argv[1]); r.Update()
g = r.GetOutput()
g.GetFieldData().Initialize()
w = vtk.vtkXMLUnstructuredGridWriter(); w.SetFileName(sys.argv[2]); w.SetInputData(g); w.SetDataModeToBinary(); w.Write()

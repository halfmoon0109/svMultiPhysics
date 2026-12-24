#!/usr/bin/env python3
"""Copy test cases and rewrite their VTK files so that old readers can read them.

Why this exists: on Ubuntu 24.04 the system VTK 9.1 (with expat 2.6) cannot
read .vtu/.vtp files that have an AppendedData section ("Error parsing XML
... not well-formed"), so the solver cannot read the meshes of tests/cases
there, and meshio 5.3.5 cannot read the stored reference results
(AppendedData in base64: "Incorrect padding"). Newer VTK, as in the
project's own Docker image, reads the files as they are and needs none of
this.

What it does, without changing a value:
  mesh/**/*.vtu, *.vtp   rewritten with the data inline (binary, uncompressed)
  result_*.vtu           rewritten the way the solver writes its own results
                         (appended, raw, zlib), which meshio reads

It needs the Python package 'vtk' (pip), not the system VTK.

usage: reencode_cases.py SRC_CASES_DIR DST_CASES_DIR case [case ...]
   eg: reencode_cases.py tests/cases /tmp/cases fsi/pipe_3d fsi/pipe_RCR_3d

Then run the solver or tests/fsils_dev/compare_runs.py on the copies
(CASES_DIR=/tmp/cases), or copy tests/*.py next to them to run pytest there.
"""
import os
import shutil
import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy


def same_arrays(a, b):
    """True if the point and cell arrays of two data sets have the same bits."""
    for da, db in ((a.GetPointData(), b.GetPointData()), (a.GetCellData(), b.GetCellData())):
        if da.GetNumberOfArrays() != db.GetNumberOfArrays():
            return False
        for i in range(da.GetNumberOfArrays()):
            x, y = da.GetArray(i), db.GetArray(da.GetArrayName(i))
            if x is None or y is None:
                continue
            if vtk_to_numpy(x).tobytes() != vtk_to_numpy(y).tobytes():
                return False
    if a.GetNumberOfPoints() != b.GetNumberOfPoints():
        return False
    if a.GetNumberOfPoints() > 0:
        if vtk_to_numpy(a.GetPoints().GetData()).tobytes() != vtk_to_numpy(b.GetPoints().GetData()).tobytes():
            return False
    return True


def rewrite(path, inline):
    if path.endswith('.vtu'):
        make_reader, make_writer = vtk.vtkXMLUnstructuredGridReader, vtk.vtkXMLUnstructuredGridWriter
    else:
        make_reader, make_writer = vtk.vtkXMLPolyDataReader, vtk.vtkXMLPolyDataWriter
    reader = make_reader()
    reader.SetFileName(path)
    reader.Update()
    data = reader.GetOutput()
    writer = make_writer()
    writer.SetFileName(path)
    writer.SetInputData(data)
    if inline:
        writer.SetDataModeToBinary()
        writer.SetCompressorTypeToNone()
    else:
        writer.SetDataModeToAppended()
        writer.EncodeAppendedDataOff()
        writer.SetCompressorTypeToZLib()
    if writer.Write() != 1:
        sys.exit('could not write ' + path)
    check = make_reader()
    check.SetFileName(path)
    check.Update()
    if not same_arrays(data, check.GetOutput()):
        sys.exit('the rewritten file does not hold the same values: ' + path)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    src_root, dst_root = sys.argv[1], sys.argv[2]
    for case in sys.argv[3:]:
        src, dst = os.path.join(src_root, case), os.path.join(dst_root, case)
        if os.path.abspath(src) == os.path.abspath(dst):
            sys.exit('source and destination are the same directory: ' + src)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        count = 0
        for base, _, files in os.walk(dst):
            for name in sorted(files):
                path = os.path.join(base, name)
                in_mesh = os.path.relpath(base, dst).split(os.sep)[0] == 'mesh'
                if in_mesh and name.endswith(('.vtu', '.vtp')):
                    rewrite(path, inline=True)
                    count += 1
                elif base == dst and name.startswith('result_') and name.endswith('.vtu'):
                    rewrite(path, inline=False)
                    count += 1
        print(case, count, 'files rewritten')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Copy test cases and rewrite their VTK files so that old readers can read them.

Why this exists: on Ubuntu 24.04 the system VTK 9.1 (with expat 2.6) cannot
read .vtu/.vtp files that have an AppendedData section ("Error parsing XML
... not well-formed"), so the solver cannot read the meshes of tests/cases
there, and meshio 5.3.5 cannot read the stored reference results
(AppendedData in base64: "Incorrect padding"). Newer VTK, as in the
project's own Docker image, reads the files as they are and needs none of
this.

What it does: every .vtu and .vtp file of the copy is rewritten with its
data inline (binary, zlib), which the solver's VTK and meshio both read.
No value changes: each rewritten file is read back and compared bit for
bit with what was read from the original.

It needs the Python package 'vtk' (pip), not the system VTK.

usage: reencode_cases.py SRC_CASES_DIR DST_CASES_DIR [case ...]
   eg: reencode_cases.py tests/cases /tmp/work/tests/cases fsi/pipe_3d fsi/pipe_RCR_3d
       reencode_cases.py tests/cases /tmp/work/tests/cases          (all of them)

Then run the solver or tests/fsils_dev/compare_runs.py on the copies
(CASES_DIR=/tmp/work/tests/cases), or copy tests/*.py to /tmp/work/tests
and run pytest there.
"""
import os
import shutil
import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy


def same_values(a, b):
    """True if two data sets have the same points, cells and arrays, bit for bit."""
    if a.GetNumberOfPoints() != b.GetNumberOfPoints() or a.GetNumberOfCells() != b.GetNumberOfCells():
        return False
    if a.GetNumberOfPoints() > 0:
        if vtk_to_numpy(a.GetPoints().GetData()).tobytes() != vtk_to_numpy(b.GetPoints().GetData()).tobytes():
            return False
    for i in range(a.GetNumberOfCells()):
        ca, cb = a.GetCell(i), b.GetCell(i)
        if ca.GetCellType() != cb.GetCellType() or ca.GetNumberOfPoints() != cb.GetNumberOfPoints():
            return False
        if any(ca.GetPointId(k) != cb.GetPointId(k) for k in range(ca.GetNumberOfPoints())):
            return False
    for da, db in ((a.GetPointData(), b.GetPointData()), (a.GetCellData(), b.GetCellData()),
                   (a.GetFieldData(), b.GetFieldData())):
        if da.GetNumberOfArrays() != db.GetNumberOfArrays():
            return False
        for i in range(da.GetNumberOfArrays()):
            x, y = da.GetAbstractArray(i), db.GetAbstractArray(da.GetArrayName(i))
            if y is None or x.GetNumberOfValues() != y.GetNumberOfValues():
                return False
            if isinstance(x, vtk.vtkDataArray):
                if vtk_to_numpy(x).tobytes() != vtk_to_numpy(y).tobytes():
                    return False
            elif any(x.GetVariantValue(k).ToString() != y.GetVariantValue(k).ToString()
                     for k in range(x.GetNumberOfValues())):
                return False
    return True


def rewrite(path):
    if path.endswith('.vtu'):
        make_reader, make_writer = vtk.vtkXMLUnstructuredGridReader, vtk.vtkXMLUnstructuredGridWriter
    else:
        make_reader, make_writer = vtk.vtkXMLPolyDataReader, vtk.vtkXMLPolyDataWriter
    reader = make_reader()
    reader.SetFileName(path)
    reader.Update()
    data = reader.GetOutput()
    if data.GetNumberOfPoints() == 0 and os.path.getsize(path) > 0 and reader.GetErrorCode() != 0:
        sys.exit('could not read ' + path)
    writer = make_writer()
    writer.SetFileName(path + '.tmp')
    writer.SetInputData(data)
    writer.SetDataModeToBinary()
    writer.SetCompressorTypeToZLib()
    if writer.Write() != 1:
        sys.exit('could not write ' + path)
    check = make_reader()
    check.SetFileName(path + '.tmp')
    check.Update()
    if not same_values(data, check.GetOutput()):
        sys.exit('the rewritten file does not hold the same values: ' + path)
    os.replace(path + '.tmp', path)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src_root, dst_root = sys.argv[1], sys.argv[2]
    cases = sys.argv[3:] or ['.']
    for case in cases:
        src, dst = os.path.normpath(os.path.join(src_root, case)), os.path.normpath(os.path.join(dst_root, case))
        if os.path.abspath(src) == os.path.abspath(dst):
            sys.exit('source and destination are the same directory: ' + src)
        if not os.path.isdir(src):
            sys.exit('no such case: ' + src)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*-procs'))
        count = 0
        for base, _, files in os.walk(dst):
            for name in sorted(files):
                if name.endswith(('.vtu', '.vtp')):
                    rewrite(os.path.join(base, name))
                    count += 1
        print(case, count, 'files rewritten')


if __name__ == '__main__':
    main()

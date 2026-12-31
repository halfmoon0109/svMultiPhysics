#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
# SPDX-License-Identifier: BSD-3-Clause
"""Mutation run for the solver layer of the FSILS device solver.

The solver layer is Code/Source/linear_solver/device/fsils_dev_solver.cpp
with the places where FSILS reaches it (solve.cpp, lhs.cpp). Part 2 of the
test program (device/fsils_dev_test_solver.cpp, 'fsils_dev_test --only
solver') is supposed to notice when one of them is wrong. This script
measures that: it puts ONE deliberate defect at a time into a scratch copy
of Code/Source/linear_solver, compiles the changed file, links it in front
of the FSILS library of an existing build and runs the test on 1, 2 and 4
MPI processes.

A defect is 'detected' when a run fails (its exit status is not 0), dies or
hangs; the runs of a defect stop at the first that detects it. A defect
that is not detected is a hole in the tests, or a change that no test can
see: every such line needs an explanation.

A run hangs when it writes nothing for --quiet seconds, or does not end
within --timeout seconds. The test runs with --verbose, which prints every
check, so that a program that is alive keeps writing: on a machine that
other programs use as well, a run on as many processes as there are cores
can take fifty times what it takes alone, and the time a run takes says
little about whether it still makes progress. With Open MPI most of that
goes away with OMPI_MCA_mpi_yield_when_idle=1 in the environment (the
launcher hands it on): a process that waits for a message then gives up
the processor instead of spinning. Two runs of part 2 on 4 processes at the
same time on 4 cores took 125 s without it and 3 s with it.

Each defect is a textual replacement in one file. A text that does not
occur exactly once in its file is reported as 'MUTATION DID NOT APPLY': the
source has changed and the entry has to be brought up to date.

usage: mutate_solver.py SOURCE_DIR BUILD_DIR WORK_DIR [options] [index ...]

  SOURCE_DIR  Code/Source of the tree under test
  BUILD_DIR   a CMake build directory of svMultiPhysics made from the same
              sources without CUDA. Only read: the compiler flags of the
              FSILS library and of the test program (flags.make), the link
              line of the test program (link.txt) and, through it, the
              library and the objects that are not compiled here.
  WORK_DIR    a scratch directory; it is created, and what the script
              made there before is replaced
  index       numbers of the defects to run (see --list); default: all

options:
  --list            print the defects with their numbers and stop
  --check           only see whether every defect applies to the sources
  --quiet S         a run that writes nothing for S seconds hangs (default
                    60; the longest silence of a run without a defect is
                    printed with the first line)
  --timeout S       upper limit for one run of the test in seconds (default
                    900)
  --np "1 2 4"      the numbers of processes
  --mpirun "CMD"    the launcher (default: mpirun --oversubscribe, with
                    --allow-run-as-root for root)

What is built: the three sources of the test program, once, from the copy;
for every defect the changed file only. The object of the changed file
comes before the library on the link line, so that the linker takes it and
leaves the member of the library that defines the same symbols. The run
without a defect comes first; if it does not pass on every number of
processes, nothing else is tried.
"""
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

S = 'device/fsils_dev_solver.cpp'
LIBRARY_TARGET = 'Source/linear_solver/CMakeFiles/_simvascular_linear_solver.dir'
TEST_TARGET = 'Source/linear_solver/CMakeFiles/fsils_dev_test.dir'
TEST_SOURCES = ['device/fsils_dev_test.cpp', 'device/fsils_dev_test_backend.cpp', 'device/fsils_dev_test_solver.cpp']

# (name, file below linear_solver, text that occurs exactly once, replacement)
M = [
 ('baseline: no change', S, '', ''),

 # --- flatten_faces: the lists of the coupled faces
 ('flatten_faces: the components of a face are not limited to the unknowns of a node', S,
  "    const int ncomp = std::min(face.dof, dof);\n", "    const int ncomp = face.dof;\n"),
 ('flatten_faces: a coupled face without components is accepted', S,
  "    if (ncomp < 1) {\n      return faces_without_components;\n    }\n", ""),
 ('flatten_faces: coupled faces with different numbers of components are accepted', S,
  "    } else if (faces.ncomp != ncomp) {\n      return faces_of_mixed_size;\n    }\n", "    }\n"),
 ('flatten_faces: the unknowns of a node are taken as the number of components', S,
  "      faces.ncomp = ncomp;\n", "      faces.ncomp = dof;\n"),
 ('flatten_faces: no face counts as coupled', S, "    faces.coupled = true;\n", "    faces.coupled = false;\n"),
 ('flatten_faces: a face that is not coupled gets entries too', S,
  "    if (face.coupledFlag) {\n      const int nGather", "    if (true) {\n      const int nGather"),
 ('flatten_faces: the gather list has the unscaled flow rate derivative', S,
  "          faces.gVal.push_back(face.scaled_flowrate_derivative(i, a));", "          faces.gVal.push_back(face.flowrate_derivative(i, a));"),
 ('flatten_faces: the scatter list has the unscaled unit pressure load', S,
  "          faces.sVal.push_back(face.scaled_unit_pressure_load(i, a));", "          faces.sVal.push_back(face.unit_pressure_load(i, a));"),
 ('flatten_faces: the resistance of a face is dropped', S, "      faces.coef[faIn] = face.res;\n", "      faces.coef[faIn] = 1.0;\n"),
 ('flatten_faces: the gather offsets are those of the scatter list', S,
  "    faces.gOff[faIn + 1] = static_cast<int>(faces.gNode.size());", "    faces.gOff[faIn + 1] = static_cast<int>(faces.sNode.size());"),
 ('flatten_faces: the scatter offsets are those of the gather list', S,
  "    faces.sOff[faIn + 1] = static_cast<int>(faces.sNode.size());", "    faces.sOff[faIn + 1] = static_cast<int>(faces.gNode.size());"),
 ('flatten_faces: a node of two coupled faces is accepted', S,
  "  if (std::adjacent_find(target.begin(), target.end()) != target.end()) {", "  if (false) {"),
 ('flatten_faces: the scatter nodes are not sorted before equal neighbours are looked for', S,
  "  std::sort(target.begin(), target.end());\n", ""),
 ('flatten_faces: nodes that come twice are looked for in the gather list', S,
  "  std::vector<int> target(faces.sNode);", "  std::vector<int> target(faces.gNode);"),
 ('flatten_faces: the lists of an earlier call are kept', S,
  "  faces = FaceLists();\n  const int nFaces = lhs.nFaces;", "  const int nFaces = lhs.nFaces;"),
 ('flatten_faces: the rows of the scatter values are not checked', S,
  "          && (face.scaled_unit_pressure_load.nrows() < ncomp || face.scaled_unit_pressure_load.ncols() < nScatter))) {",
  "          && (face.scaled_unit_pressure_load.ncols() < nScatter))) {"),

 # --- System: the copy of an lhs
 ('System: what the neighbours sent for a node is added in descending order of the buffer', S,
  "    for (int p = 0; p < nPack; p++) {\n      haloPos[next[slot[packNode[p]]]++] = p;",
  "    for (int p = nPack - 1; p >= 0; p--) {\n      haloPos[next[slot[packNode[p]]]++] = p;"),
 ('System: a communication list may name the node after the last', S, "      if (k < 0 || k >= nNo_) {", "      if (k < 0 || k > nNo_) {"),
 ('matches: the number of nodes is not compared', S, "  if (lhs.nNo != nNo_ || lhs.mynNo != mynNo_", "  if (lhs.mynNo != mynNo_"),
 ('matches: the number of own nodes is not compared', S, "lhs.nNo != nNo_ || lhs.mynNo != mynNo_ || lhs.nnz != nnz_", "lhs.nNo != nNo_ || lhs.nnz != nnz_"),
 ('matches: the number of matrix entries is not compared', S, " || lhs.nnz != nnz_ || lhs.rowPtr.data() != rowPtr_", " || lhs.rowPtr.data() != rowPtr_"),
 ('matches: the addresses of rowPtr and colPtr are not compared', S,
  " || lhs.rowPtr.data() != rowPtr_\n      || lhs.colPtr.data() != colPtr_", ""),
 ('matches: the number of processes is not compared', S, " || lhs.commu.nTasks != nTasks_ || lhs.commu.comm != comm_) {", " || lhs.commu.comm != comm_) {"),
 ('matches: the communicator is not compared', S, " || lhs.commu.comm != comm_) {", ") {"),
 ('matches: the number of exchange lists is not compared', S, "  if (nReq != reqRank_.size()) {\n    return false;\n  }\n", ""),
 ('matches: the neighbour of an exchange list is not compared', S, "    if (lhs.cS[i].iP != reqRank_[i] || lhs.cS[i].n", "    if (lhs.cS[i].n"),
 ('matches: the length of an exchange list is not compared', S,
  " || lhs.cS[i].n != reqOff_[i+1] - reqOff_[i] || lhs.cS[i].ptr.data() != reqPtr_[i]) {", " || lhs.cS[i].ptr.data() != reqPtr_[i]) {"),
 ('matches: the addresses of the exchange lists are not compared', S, " || lhs.cS[i].ptr.data() != reqPtr_[i]) {", ") {"),
 ('set_values: values of another shape are accepted', S,
  "  if (nnz_ > 0 && (Val.nrows() != dof_ * dof_ || Val.ncols() != nnz_)) {", "  if (false) {"),
 ('upload: a vector of another shape is accepted', S, "  if (h.nrows() != dof_ || h.ncols() != nNo_) {", "  if (false) {"),
 ('set_faces: the faces are applied also when none is coupled', S, "  fCoupled_ = faces.coupled;", "  fCoupled_ = true;"),
 ('set_faces: the resistances of the first solve are kept', S,
  "  fCoef_ = faces.coef;", "  if (fCoef_.empty()) {\n    fCoef_ = faces.coef;\n  }"),
 ('work: more vectors are never made', S, "  if (count > workCount_) {", "  if (work_ == nullptr) {"),

 # --- the operations of a System
 ('mul: the product without what the other processes add', S, "    be_.spmv(A_, x, y);\n  }\n  commu(y);", "    be_.spmv(A_, x, y);\n  }"),
 ('commu: what the neighbours sent is not added', S, "  be_.halo_unpack_add(A_, rBuf_.data(), x);\n", ""),
 ('commu: every request sends the start of the buffer', S, "MPI_Isend(sBuf_.data() + first, n,", "MPI_Isend(sBuf_.data(), n,"),
 ('commu: every request receives into the start of the buffer', S, "MPI_Irecv(rBuf_.data() + first, n,", "MPI_Irecv(rBuf_.data(), n,"),
 ('commu: the length of a request is counted in nodes, not in values', S,
  "    const int n = (reqOff_[i+1] - reqOff_[i]) * dof_;", "    const int n = reqOff_[i+1] - reqOff_[i];"),
 ('commu: the place of a request in the buffer is counted in nodes, not in values', S,
  "    const size_t first = static_cast<size_t>(dof_) * static_cast<size_t>(reqOff_[i]);", "    const size_t first = static_cast<size_t>(reqOff_[i]);"),
 ('commu: a process without neighbours makes (and counts) an exchange', S,
  "  if (nReq == 0) {\n    return;\n  }\n  const Timed timed(profile_, Profile::halo);", "  const Timed timed(profile_, Profile::halo);"),
 ('add_bc: the sums of the faces are not added up over the processes', S,
  "  be_.bc_gather(A_, x, fSum_.data());\n  if (nTasks_ > 1) {", "  be_.bc_gather(A_, x, fSum_.data());\n  if (false) {"),
 ('add_bc: the sums of this process are used instead of those of all', S,
  "    be_.bc_scatter(A_, fCoef_.data(), fSumAll_.data(), y);", "    be_.bc_scatter(A_, fCoef_.data(), fSum_.data(), y);"),
 ('add_bc: the largest sum of a process instead of the sum over the processes', S,
  "static_cast<int>(fSum_.size()), cm_mod::mpreal, MPI_SUM, comm_);", "static_cast<int>(fSum_.size()), cm_mod::mpreal, MPI_MAX, comm_);"),
 ('add_bc: the sum of the last face is not added up over the processes', S,
  "static_cast<int>(fSum_.size()), cm_mod::mpreal, MPI_SUM, comm_);", "static_cast<int>(fSum_.size()) - 1, cm_mod::mpreal, MPI_SUM, comm_);"),
 ('add_bc: the sums are taken from the vector that is updated', S,
  "  be_.bc_gather(A_, x, fSum_.data());", "  be_.bc_gather(A_, y, fSum_.data());"),
 ('commu: the sends are not waited for', S,
  "  be_.halo_unpack_add(A_, rBuf_.data(), x);\n\n  for (int i = 0; i < nReq; i++) {\n    MPI_Status stat;\n    MPI_Wait(&sReq_[i], &stat);\n  }\n",
  "  be_.halo_unpack_add(A_, rBuf_.data(), x);\n"),
 ('add_bc: runs (and is counted) also when no face is coupled', S,
  "  if (!fCoupled_) {\n    return;\n  }\n  const Timed timed(profile_, Profile::faces);", "  const Timed timed(profile_, Profile::faces);"),
 ('dot: not added up over the processes', S,
  "  if (nTasks_ == 1) {\n    return result;\n  }\n\n  double tmp = 0.0;\n  MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n  return tmp;",
  "  return result;"),
 ('dot: the largest instead of the sum over the processes', S,
  "  MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_SUM, comm_);\n  return tmp;",
  "  MPI_Allreduce(&result, &tmp, 1, cm_mod::mpreal, MPI_MAX, comm_);\n  return tmp;"),
 ('dot: the product of the first vector with itself', S, "  double result = be_.dot(A_, u, v);", "  double result = be_.dot(A_, u, u);"),
 ('norm: not added up over the processes', S,
  "  double result = be_.dot(A_, u, u);\n\n  if (nTasks_ != 1) {", "  double result = be_.dot(A_, u, u);\n\n  if (false) {"),
 ('norm: the square root is left out', S, "  return sqrt(result);", "  return result;"),
 ('mdot: the largest instead of the sum over the processes', S,
  "MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);", "MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_MAX, comm_);"),
 ('mdot: the last product is not added up over the processes', S,
  "  MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);",
  "  out[count - 1] = local_[count - 1];\n  MPI_Allreduce(local_.data(), out, count - 1, cm_mod::mpreal, MPI_SUM, comm_);"),
 ('mdot: one MPI reduction for every product instead of one for all', S,
  "  MPI_Allreduce(local_.data(), out, count, cm_mod::mpreal, MPI_SUM, comm_);",
  "  for (int j = 0; j < count; j++) {\n    MPI_Allreduce(local_.data() + j, out + j, 1, cm_mod::mpreal, MPI_SUM, comm_);\n  }"),
 ('mdot: not added up over the processes', S,
  "  if (nTasks_ == 1) {\n    be_.mdot(A_, U, count, w, out);\n    return;\n  }", "  if (true) {\n    be_.mdot(A_, U, count, w, out);\n    return;\n  }"),
 ('axpy: subtracts', S, "  be_.axpy(A_, a, x, y);", "  be_.axpy(A_, -a, x, y);"),
 ('scal: divides', S, "  be_.scal(A_, a, x);", "  be_.div(A_, a, x);"),
 ('div: multiplies with the reciprocal', S, "  be_.div(A_, a, x);", "  be_.scal(A_, 1.0 / a, x);"),
 ('sub_rev: u - r instead of r - u', S, "  be_.sub_rev(A_, r, u);", "  be_.axpy(A_, -1.0, r, u);"),
 ('maxpy: the last vector is left out', S, "  be_.maxpy(A_, U, count, coef, w);", "  be_.maxpy(A_, U, count - 1, coef, w);"),
 ('zero: the vector is left as it is', S,
  "  const Timed timed(profile_, Profile::updates);\n  be_.vec_zero(A_, x);", "  const Timed timed(profile_, Profile::updates);"),
 ('copy: nothing is copied', S,
  "  const Timed timed(profile_, Profile::updates);\n  be_.copy(A_, x, y);", "  const Timed timed(profile_, Profile::updates);"),
 ('profile: an update is counted as a reduction', S,
  "  const Timed timed(profile_, Profile::updates);\n  be_.axpy(A_, a, x, y);", "  const Timed timed(profile_, Profile::reductions);\n  be_.axpy(A_, a, x, y);"),
 ('profile: the products are not counted', S, "    const Timed timed(profile_, Profile::product);\n", ""),
 ('profile: a vector brought to the host is not counted as a transfer', S,
  "  const Timed timed(profile_, Profile::transfers);\n  be_.vec_download(A_, h.data(), x);", "  be_.vec_download(A_, h.data(), x);"),
 ('profile: seconds are measured without being asked for', S,
  "      if (profile_.timed) {\n        profile_.seconds[class_] += MPI_Wtime() - start_;",
  "      if (true) {\n        profile_.seconds[class_] += MPI_Wtime() - start_;"),
 ('profile: the calls are not counted', S, "      profile_.calls[class_]++;\n", ""),

 # --- Solver: the copies it keeps
 ('Solver::system: a copy is used whatever the lhs has become', S, "    if (it->second->matches(lhs)) {", "    if (true) {"),
 ('Solver::system: a new copy for every solve', S, "    if (it->second->matches(lhs)) {", "    if (false) {"),
 ('Solver::system: one copy for both numbers of unknowns of an lhs', S,
  "  const std::pair<const FSILS_lhsType*, int> key(&lhs, dof);", "  const std::pair<const FSILS_lhsType*, int> key(&lhs, 0);"),
 ('Solver::system: the copies of the structure are not counted', S, "  structureCopies_++;\n", ""),
 ('Solver::invalidate: forgets nothing', S, "    if (it->first.first == &lhs) {", "    if (false) {"),
 ('Solver::invalidate: forgets the copies of every lhs', S, "    if (it->first.first == &lhs) {", "    if (true) {"),
 ('Solver::release: keeps the copies', S, "  while (!systems_.empty()) {", "  while (false) {"),
 ('after_setup: called again at every solve', S, "    after_setup = nullptr;\n", ""),
 ('after_setup: never called', S, "    call();\n", ""),
 ('after_setup: not called by a first solve of GMRES', S,
  "  sys.zero(X);\n  setup_done_();\n\n  Array<double> h(ls.sD + 1, ls.sD);", "  sys.zero(X);\n\n  Array<double> h(ls.sD + 1, ls.sD);"),
 ('after_setup: not called by a first solve of CG', S, "  sys.copy(dR, P);\n  setup_done_();\n", "  sys.copy(dR, P);\n"),

 ('~System: the line of a release that fails does not name the process', S,
  'say_stderr("[fsils_dev] " + process_name() + ": " + e.what() + " (while a device copy of an FSILS matrix was destroyed)");',
  'say_stderr(std::string(e.what()) + " (while a device copy of an FSILS matrix was destroyed)");'),
 ('~System: a release that fails is not said', S,
  '      say_stderr("[fsils_dev] " + process_name() + ": " + e.what() + " (while a device copy of an FSILS matrix was destroyed)");\n',
  '      (void)e;\n'),
 ('~System: a release that fails leaves the destructor as an exception', S,
  "  try {\n    try {\n      release();\n    } catch (const std::exception& e) {",
  "  release();\n  try {\n    try {\n    } catch (const std::exception& e) {"),
 ('~System: memory that runs out while the line is put together leaves the destructor as an exception', S,
  'destroyed)");\n    }\n  } catch (...) {\n    std::fputs(', 'destroyed)");\n    }\n  } catch (...) {\n    throw;\n    std::fputs('),

 # --- orthogonalisation
 ('cgs2: the column of H without the second pass', S, "      h(j, i) = h1_[j] + h2_[j];", "      h(j, i) = h1_[j];"),
 ('cgs2: the first pass adds instead of subtracting', S,
  "    sys.mdot(u, n, w, h1_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = -h1_[j];",
  "    sys.mdot(u, n, w, h1_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = h1_[j];"),
 ('cgs2: the second pass adds instead of subtracting', S,
  "    sys.mdot(u, n, w, h2_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = -h2_[j];",
  "    sys.mdot(u, n, w, h2_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = h2_[j];"),
 ('cgs2: projects on one vector less', S, "    const int n = i + 1;\n    h1_.resize", "    const int n = (i > 0) ? i : 1;\n    h1_.resize"),
 ('cgs2: the second pass is left out', S,
  "    sys.mdot(u, n, w, h2_.data());\n    for (int j = 0; j < n; j++) {\n      coef_[j] = -h2_[j];\n    }\n    sys.maxpy(u, n, coef_.data(), w);\n", ""),
 ('mgs: the update adds instead of subtracting', S, "      sys.axpy(-h(j, i), uj, w);", "      sys.axpy(h(j, i), uj, w);"),
 ('mgs: the last of the earlier vectors is skipped', S,
  "    for (int j = 0; j <= i; j++) {\n      const double* uj", "    for (int j = 0; j < i || j == 0; j++) {\n      const double* uj"),
 ('orthogonalize_: the new vector is normalised by a division', S, "  sys.scal(1.0 / h(i + 1, i), w);", "  sys.div(h(i + 1, i), w);"),
 ('orthogonalize_: the new vector is not normalised', S, "  sys.scal(1.0 / h(i + 1, i), w);\n", ""),
 ('trace: the last entry of a column is missing', S,
  "    for (int j = 0; j <= i + 1; j++) {\n      column[j] = h(j, i);", "    for (int j = 0; j <= i; j++) {\n      column[j] = h(j, i);"),
 ('trace: nothing is written', S, "  if (trace != nullptr) {", "  if (false) {"),

 # --- gmres_v
 ('gmres: a Krylov space of dimension 0 is taken', S, "  if (ls.sD < 1) {", "  if (ls.sD < 0) {"),
 ('gmres: the reason of an earlier refusal is kept', S, "  whyNot_.clear();\n", ""),
 ('gmres: the processes do not agree on what is wrong with the faces', S,
  "  if (anyCoupled && lhs.commu.nTasks > 1) {", "  if (false) {"),
 ('gmres: the processes agree on the faces in a reduction also when no face is coupled', S,
  "  if (anyCoupled && lhs.commu.nTasks > 1) {", "  if (lhs.commu.nTasks > 1) {"),
 ('gmres: the smallest problem of the processes instead of the largest', S,
  "MPI_Allreduce(&problem, &all, 1, MPI_INT, MPI_MAX, lhs.commu.comm);", "MPI_Allreduce(&problem, &all, 1, MPI_INT, MPI_MIN, lhs.commu.comm);"),
 ('gmres: faces the device cannot take are taken', S, "  if (problem != faces_fine) {", "  if (false) {"),
 ('gmres: ls.iNorm is not set', S, "  ls.iNorm = eps;\n", ""),
 ('gmres: ls.fNorm is not set before the first cycle', S, "  ls.fNorm = eps;\n", ""),
 ('gmres: the smaller of the two tolerances', S, "  eps = std::max(ls.absTol, ls.relTol*eps);", "  eps = std::min(ls.absTol, ls.relTol*eps);"),
 ('gmres: ls.itr is not reset', S, "  ls.itr = 0;\n  int last_i = 0;", "  int last_i = 0;"),
 ('gmres: ls.success is not reset', S,
  "  ls.success = false;\n  double eps = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);", "  double eps = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);"),
 ('gmres: face.nS is not computed', S, "  add_bc_mul::compute_coupled_face_norms(lhs, dof - 1);\n", ""),
 ('gmres: face.nS over all unknowns of a node', S, "compute_coupled_face_norms(lhs, dof - 1);", "compute_coupled_face_norms(lhs, dof);"),
 ('gmres: no early exit when the norm equals the tolerance', S, "  if (ls.iNorm <= ls.absTol) {", "  if (ls.iNorm < ls.absTol) {"),
 ('gmres: a right-hand side below the tolerance is left as it was', S,
  "    ls.success = true;\n    R = 0.0;\n    return true;", "    ls.success = true;\n    return true;"),
 ('gmres: the early exit does not report success', S, "    ls.dB = 0.0;\n    ls.success = true;\n    R = 0.0;", "    ls.dB = 0.0;\n    R = 0.0;"),
 ('gmres: the early exit leaves ls.dB', S, "    ls.dB = 0.0;\n    ls.success = true;", "    ls.success = true;"),
 ('gmres: the early exit leaves the time of the start in ls.callD', S, "    ls.callD = std::numeric_limits<double>::epsilon();\n", ""),
 ('gmres: the device copy is made before the early exit', S,
  "  if (ls.iNorm <= ls.absTol) {\n    ls.callD", "  system(lhs, dof);\n  if (ls.iNorm <= ls.absTol) {\n    ls.callD"),
 ('gmres: ls.callD is the time of the start, not the duration', S,
  "  sys.download(R, X);\n  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;\n  ls.dB  = 10.0",
  "  sys.download(R, X);\n  ls.dB  = 10.0"),
 ('gmres: a cycle is not counted as an iteration', S,
  "    ls.dB = ls.fNorm;\n    ls.itr = ls.itr + 1;\n    sys.mul(X, u);", "    ls.dB = ls.fNorm;\n    sys.mul(X, u);"),
 ('gmres: a step is not counted as an iteration', S, "      ls.itr = ls.itr + 1;\n      last_i = i;", "      last_i = i;"),
 ('gmres: the first Krylov vector is normalised by a multiplication', S, "    sys.div(err[0], u);", "    sys.scal(1.0 / err[0], u);"),
 ('gmres: the residual of a restart without the coupled faces', S, "    sys.mul(X, u);\n\n    sys.add_bc(X, u);\n", "    sys.mul(X, u);\n"),
 ('gmres: the Krylov vectors without the coupled faces', S, "      sys.add_bc(u_slice, u_slice_1);\n", ""),
 ('gmres: the residual with the wrong sign (u = u - R)', S, "    sys.sub_rev(dR, u);", "    sys.axpy(-1.0, dR, u);"),
 ('gmres: ls.fNorm is taken one entry early', S, "    ls.fNorm = fabs(err(last_i+1));", "    ls.fNorm = fabs(err(last_i));"),
 ('gmres: ls.dB with the factor 20', S, "  ls.dB  = 10.0 * log(ls.fNorm / ls.dB);", "  ls.dB  = 20.0 * log(ls.fNorm / ls.dB);"),
 ('gmres with mgs: the update of the solution leaves out the last vector', S,
  "      for (int j = 0; j <= last_i; j++) {\n        sys.axpy(y(j), u + len * static_cast<size_t>(j), X);",
  "      for (int j = 0; j < last_i; j++) {\n        sys.axpy(y(j), u + len * static_cast<size_t>(j), X);"),
 ('gmres with cgs2: the update of the solution leaves out the last vector', S,
  "      sys.maxpy(u, last_i + 1, y.data(), X);", "      sys.maxpy(u, last_i, y.data(), X);"),
 ('gmres: X is not cleared', S,
  "  sys.upload(dR, R);\n  sys.zero(X);\n  setup_done_();\n\n  Array<double> h", "  sys.upload(dR, R);\n  setup_done_();\n\n  Array<double> h"),
 ('gmres: one work vector too few', S, "sys.work(static_cast<size_t>(ls.sD) + 3);", "sys.work(static_cast<size_t>(ls.sD) + 2);"),
 ('gmres: the matrix values are sent with a new copy of the structure only', S,
  "  sys.set_values(Val);\n  sys.set_faces(faces);",
  "  static long valuesOf = -1;\n  if (valuesOf != structureCopies_) {\n    sys.set_values(Val);\n    valuesOf = structureCopies_;\n  }\n  sys.set_faces(faces);"),
 ('gmres: the coupled faces are sent with a new copy of the structure only', S,
  "  sys.set_values(Val);\n  sys.set_faces(faces);",
  "  sys.set_values(Val);\n  static long facesOf = -1;\n  if (facesOf != structureCopies_) {\n    sys.set_faces(faces);\n    facesOf = structureCopies_;\n  }"),
 ('gmres: a residual of exactly 0 at a restart is not an error', S,
  "    if (err[0] == 0.0) {\n      throw SolverError(", "    if (false) {\n      throw SolverError("),
 ('gmres: convergence within a cycle does not set ls.success', S,
  "      if (fabs(err(i+1)) < eps) {\n        ls.success = true;\n        break;", "      if (fabs(err(i+1)) < eps) {\n        break;"),
 ('gmres: success although the tolerance was not met', S,
  "    ls.fNorm = fabs(err(last_i+1));\n    if (ls.success) {", "    ls.fNorm = fabs(err(last_i+1));\n    ls.success = true;\n    if (ls.success) {"),
 ('gmres: the cycles go on after convergence', S,
  "    ls.fNorm = fabs(err(last_i+1));\n    if (ls.success) {\n      break;\n    }\n", "    ls.fNorm = fabs(err(last_i+1));\n"),
 ('gmres: the new residual of a rotation with the wrong sign', S, "      err(i+1) = -s(i)*err(i);", "      err(i+1) = s(i)*err(i);"),
 ('gmres: the convergence test without the absolute value', S, "      if (fabs(err(i+1)) < eps) {", "      if (err(i+1) < eps) {"),
 ('gmres: an earlier rotation applied with the wrong sign', S,
  "        h(j+1,i) = -s(j)*h(j,i) + c(j)*h(j+1,i);", "        h(j+1,i) = s(j)*h(j,i) + c(j)*h(j+1,i);"),
 ('gmres: the solution is not brought back', S,
  "  // R = X\n  sys.download(R, X);\n  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;\n  ls.dB  = 10.0",
  "  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;\n  ls.dB  = 10.0"),

 # --- cgrad_v
 ('cg: P is not set to R', S, "  sys.zero(X);\n  sys.copy(dR, P);\n", "  sys.zero(X);\n"),
 ('cg: X is not cleared', S, "  sys.upload(dR, R);\n  sys.zero(X);\n  sys.copy(dR, P);", "  sys.upload(dR, R);\n  sys.copy(dR, P);"),
 ('cg: the update of the residual adds', S, "    sys.axpy(-alpha, KP, dR);", "    sys.axpy(alpha, KP, dR);"),
 ('cg: the update of the solution subtracts', S, "    sys.axpy(alpha, P, X);", "    sys.axpy(-alpha, P, X);"),
 ('cg: the new direction as P = R + beta P in the other order', S,
  "    sys.axpy(errO/err, dR, P);\n    sys.scal(err/errO, P);", "    sys.scal(err/errO, P);\n    sys.axpy(1.0, dR, P);"),
 ('cg: ls.itr one too large', S, "  ls.itr = last_i;", "  ls.itr = last_i + 1;"),
 ('cg: ls.dB with the factor 10', S, "    ls.dB = 5.0 * log(err/errO);", "    ls.dB = 10.0 * log(err/errO);"),
 ('cg: ls.dB of a zero right-hand side is not set to 0', S, "  if (errO < std::numeric_limits<double>::epsilon()) {", "  if (false) {"),
 ('cg: ls.fNorm without the square root', S, "  ls.fNorm = sqrt(err);", "  ls.fNorm = err;"),
 ('cg: the tolerance is not squared', S,
  "  double eps = pow(std::max(ls.absTol, ls.relTol* ls.iNorm), 2.0);", "  double eps = std::max(ls.absTol, ls.relTol* ls.iNorm);"),
 ('cg: the squared residual norm is not squared', S, "    err = err * err;\n", ""),
 ('cg: the matrix values are sent with a new copy of the structure only', S,
  "  sys.set_values(K);\n",
  "  static long valuesOf = -1;\n  if (valuesOf != structureCopies_) {\n    sys.set_values(K);\n    valuesOf = structureCopies_;\n  }\n"),
 ('cg: convergence does not set ls.success', S, "    if (err < eps) {\n      ls.success = true;\n      break;", "    if (err < eps) {\n      break;"),
 ('cg: ls.success is not reset', S,
  "  ls.success = false;\n  ls.iNorm = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);", "  ls.iNorm = norm::fsi_ls_normv(dof, mynNo, lhs.commu, R);"),
 ('cg: the step length from (KP, KP)', S, "    double alpha = errO / sys.dot(P, KP);", "    double alpha = errO / sys.dot(KP, KP);"),
 ('cg: ls.callD is the time of the start, not the duration', S,
  "  ls.fNorm = sqrt(err);\n  ls.callD = fsi_linear_solver::fsils_cpu_t() - ls.callD;", "  ls.fNorm = sqrt(err);"),

 # --- the switches
 ('switches: an unknown SV_FSILS_DEVICE means off', S,
  'throw std::runtime_error("SV_FSILS_DEVICE=" + device + " is not understood: use off, host or cuda");', 'return config;'),
 ('switches: SV_FSILS_DEVICE=off is not known', S, '  if (device.empty() || device == "off") {', '  if (device.empty()) {'),
 ('switches: cuda means the host back end', S, "    config.device = Config::cuda;", "    config.device = Config::host;"),
 ('switches: an unknown orthogonalisation means cgs2', S,
  'throw std::runtime_error("SV_FSILS_DEVICE_ORTH=" + orth + " is not understood: use cgs2 or mgs");', 'config.orth = Orthogonalisation::cgs2;'),
 ('switches: mgs asked for, cgs2 used', S,
  '  } else if (orth == "mgs") {\n    config.orth = Orthogonalisation::mgs;', '  } else if (orth == "mgs") {\n    config.orth = Orthogonalisation::cgs2;'),
 ('switches: SV_FSILS_DEVICE_ORTH=cgs2 is not known', S, '  if (orth.empty() || orth == "cgs2") {', '  if (orth.empty()) {'),
 ('switches: the host back end adds up in the order of a GPU by default', S,
  "    config.grid = (config.device == Config::cuda);", "    config.grid = true;"),
 ('switches: SV_FSILS_DEVICE_REDUCE=grid is ignored', S,
  '  } else if (reduce == "grid") {\n    config.grid = true;', '  } else if (reduce == "grid") {\n    config.grid = false;'),
 ('switches: the serial order is accepted for a GPU', S,
  '    if (config.device == Config::cuda) {\n      throw std::runtime_error("SV_FSILS_DEVICE_REDUCE=serial cannot be honoured by the CUDA back end: a GPU adds up "\n'
  '          "on its grid of blocks (the serial order of FSILS exists in the host back end only)");\n    }\n', ''),
 ('switches: SV_FSILS_DEVICE_REDUCE=serial means the order of a GPU', S,
  "    }\n    config.grid = false;\n  } else {", "    }\n    config.grid = true;\n  } else {"),
 ('switches: an unknown order of adding up is accepted', S,
  'throw std::runtime_error("SV_FSILS_DEVICE_REDUCE=" + reduce + " is not understood: use serial or grid");', 'config.grid = false;'),
 ('switches: a flag that is neither 1 nor 0 means 1', S,
  'throw std::runtime_error(std::string(name) + "=" + value + " is not understood: use 1 or 0");', 'return true;'),
 ('switches: a flag set to 0 is not understood', S, '  if (value.empty() || value == "0") {', '  if (value.empty()) {'),
 ('switches: a flag set to 1 is off', S, '  if (value == "1") {\n    return true;', '  if (value == "1") {\n    return false;'),
 ('switches: the profile is switched by SV_FSILS_DEVICE_SYNC', S,
  'config.profile = flag_setting("SV_FSILS_DEVICE_PROFILE");', 'config.profile = flag_setting("SV_FSILS_DEVICE_SYNC");'),
 ('switches: the waiting is switched by SV_FSILS_DEVICE_PROFILE', S,
  'config.sync = flag_setting("SV_FSILS_DEVICE_SYNC");', 'config.sync = flag_setting("SV_FSILS_DEVICE_PROFILE");'),
 ('switches: a negative device number is accepted', S, " || value < 0 || value > INT_MAX) {", " || value > INT_MAX) {"),
 ('switches: a device number that does not fit an int is accepted', S, " || value < 0 || value > INT_MAX) {", " || value < 0) {"),
 ('switches: characters after a device number are accepted', S, " || *end != '\\0' || value < 0", " || value < 0"),
 ('switches: a device number is accepted for the host back end', S,
  '    if (config.device != Config::cuda) {\n      throw std::runtime_error("SV_FSILS_DEVICE_ID=" + id + " cannot be honoured by the host back end, which has no devices");\n    }\n', ''),

 # --- agree: the same switches on every process
 ('agree: the orthogonalisation is left out of the comparison', S,
  "    if (all[i] != -all[nValues + i]) {", "    if (i != 2 && all[i] != -all[nValues + i]) {"),
 ('agree: the last switch (the profile) is left out of the comparison', S,
  "  for (int i = 1; i < nValues; i++) {\n    if (all[i]", "  for (int i = 1; i < nValues - 1; i++) {\n    if (all[i]"),
 ('agree: the first switch (the device) is left out of the comparison', S,
  "  for (int i = 1; i < nValues; i++) {\n    if (all[i]", "  for (int i = 2; i < nValues; i++) {\n    if (all[i]"),
 ('agree: the largest instead of the smallest over the processes', S,
  "MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MIN, commu.comm);", "MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MAX, commu.comm);"),
 ('agree: only the smallest values are reduced, the largest are those of the process', S,
  "MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MIN, commu.comm);", "MPI_Allreduce(local, all, nValues, MPI_INT, MPI_MIN, commu.comm);"),
 ('agree: no error on the other processes when one could not read its switches', S, "  if (all[0] == 0) {", "  if (false) {"),
 ('agree: a process that could not read its switches does not tell the others', S,
  "const int mine[nValues] = {problem == nullptr ? 1 : 0,", "const int mine[nValues] = {1,"),
 ('agree: the process that could not read its switches blames another', S,
  '  if (problem != nullptr) {\n    if (said.empty()) {\n      throw std::runtime_error(problem);\n    }\n    throw SaidError(said);\n  }\n'
  '  if (all[0] == 0) {\n'
  '    throw std::runtime_error("another process could not read its SV_FSILS_DEVICE switches (see its message)");\n  }\n',
  '  if (all[0] == 0) {\n    throw std::runtime_error("another process could not read its SV_FSILS_DEVICE switches (see its message)");\n  }\n'
  '  if (problem != nullptr) {\n    if (said.empty()) {\n      throw std::runtime_error(problem);\n    }\n    throw SaidError(said);\n  }\n'),
 ('agree: a process that could not read its switches says so only after the others know', S,
  '      say_stderr(said);\n    } catch (...) {\n      said.clear();\n    }\n  }\n  if (commu.nTasks > 1) {\n'
  '    MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MIN, commu.comm);\n  }\n\n'
  '  if (problem != nullptr) {\n    if (said.empty()) {\n      throw std::runtime_error(problem);\n    }\n    throw SaidError(said);\n',
  '    } catch (...) {\n      said.clear();\n    }\n  }\n  if (commu.nTasks > 1) {\n'
  '    MPI_Allreduce(local, all, 2 * nValues, MPI_INT, MPI_MIN, commu.comm);\n  }\n\n'
  '  if (problem != nullptr) {\n    if (said.empty()) {\n      throw std::runtime_error(problem);\n    }\n    say_stderr(said);\n    throw SaidError(said);\n'),
 ('agree: the line of a process that could not read its switches is not written', S,
  '      said = "[fsils_dev] " + process_name() + ": " + problem;\n      say_stderr(said);\n',
  '      said = "[fsils_dev] " + process_name() + ": " + problem;\n'),
 ('agree: the line of a process that could not read its switches does not name the process', S,
  '      said = "[fsils_dev] " + process_name() + ": " + problem;\n', '      said = std::string("[fsils_dev] ") + problem;\n'),
 ('agree: the switches are not compared between the processes', S,
  "  if (commu.nTasks > 1) {\n    MPI_Allreduce(local, all,", "  if (false) {\n    MPI_Allreduce(local, all,"),
 ('agree: the largest value is taken for the smallest of the negatives without the sign', S,
  "    local[nValues + i] = -mine[i];", "    local[nValues + i] = mine[i];"),
 ('agree: the wrong variable is named', S,
  '"SV_FSILS_DEVICE_SYNC", "SV_FSILS_DEVICE_PROFILE"};', '"SV_FSILS_DEVICE_PROFILE", "SV_FSILS_DEVICE_SYNC"};'),

 # --- the dispatch
 ('dispatch: switches that were refused are kept', S,
  "    agree(config, nullptr, lhs.commu);\n    st.config = config;\n    st.configured = true;",
  "    st.config = config;\n    st.configured = true;\n    agree(config, nullptr, lhs.commu);"),
 ('dispatch: the switches are read again at every solve', S, "    st.config = config;\n    st.configured = true;\n", "    st.config = config;\n"),
 ('dispatch: a back end is started although the device is off', S,
  "  if (st.config.device == Config::off) {\n    return false;\n  }\n\n  // The back end is made", "  // The back end is made"),
 ('dispatch: the NS solver is taken as CG', S, '      reason = "the NS solver";\n', ''),
 ('dispatch: the BICGS solver is taken as CG', S, '      reason = "the BICGS solver";\n', ''),
 ('dispatch: 1 or 2 unknowns per node go to the device', S, "  if (reason.empty() && dof != 3 && dof != 4) {", "  if (false) {"),
 ('dispatch: 4 unknowns per node are left to the CPU', S, "&& dof != 3 && dof != 4) {", "&& dof != 3) {"),
 ('dispatch: a solve left to the CPU for its kind is reported as done', S,
  "  if (!reason.empty()) {\n    on_cpu(st, reason);\n    return false;", "  if (!reason.empty()) {\n    on_cpu(st, reason);\n    return true;"),
 ('dispatch: a GMRES solve the device refused is reported as done', S,
  "      on_cpu(st, st.solver->why_not());\n      return false;", "      on_cpu(st, st.solver->why_not());\n      return true;"),
 ('dispatch: a GMRES solve the device refused is neither said nor counted', S, "      on_cpu(st, st.solver->why_not());\n", ""),
 ('dispatch: a GMRES solve is counted as CG', S, "    st.nGmres++;", "    st.nCg++;"),
 ('dispatch: a CG solve is not counted', S,
  "    st.solver->cgrad_v(lhs, ls.RI, dof, Val, R);\n    st.nCg++;", "    st.solver->cgrad_v(lhs, ls.RI, dof, Val, R);"),
 ('dispatch: CG is solved with GMRES', S, "  if (isGmres) {\n    if (!st.solver->gmres_v", "  if (true) {\n    if (!st.solver->gmres_v"),
 ('dispatch: a solver type FSILS does not have is counted as left to the CPU', S,
  "      // fsils_solve reports a solver type it does not know.\n      return false;",
  '      reason = "a solver FSILS does not have";\n    break;'),
 ('start: the solver is not told to measure time', S, "  solverOptions.timed = st.config.profile;", "  solverOptions.timed = false;"),
 ('start: the solver is not told the orthogonalisation', S, "  solverOptions.orth = st.config.orth;\n", ""),
 ('start: the back end is not told the order of adding up', S, "  options.grid_reduce = st.config.grid;\n", ""),
 ('start: the host back end whatever was asked for', S,
  "st.backend.reset(cuda ? make_cuda_backend(options) : make_host_backend(options));",
  "st.backend.reset(make_host_backend(options));"),
 ('start: the communicator of the processes of a node is not freed', S, "  MPI_Comm_free(&node);\n", ""),
 ('start: every process prints the first line', S, "  if (st.task == 0) {\n    Backend* backend", "  if (true) {\n    Backend* backend"),
 ('start: the first line names the other orthogonalisation', S, 'mgs ? "mgs" : "cgs2", devices.c_str());', 'mgs ? "cgs2" : "mgs", devices.c_str());'),
 ('start: the rank of the process is not kept', S, "  st.task = lhs.commu.task;\n", ""),
 ('start: the number of processes is not kept', S, "  st.nTasks = lhs.commu.nTasks;\n", ""),
 ('on_cpu: the solve is not counted', S, "  st.nCpu++;\n", ""),
 ('on_cpu: said every time', S, "  if (st.said.insert(reason).second && st.task == 0) {", "  if (st.task == 0) {"),
 ('on_cpu: said by every process', S, "  if (st.said.insert(reason).second && st.task == 0) {", "  if (st.said.insert(reason).second) {"),
 ('on_cpu: said once whatever the reason', S,
  "  if (st.said.insert(reason).second && st.task == 0) {", '  if (st.said.insert("").second && st.task == 0) {'),
 ('summary: printed by every process', S,
  '  if (st.task != 0) {\n    return;\n  }\n  std::printf("[fsils_dev] %ld solve(s)', '  std::printf("[fsils_dev] %ld solve(s)'),
 ('summary: the numbers of GMRES and CG solves change places', S,
  "st.nGmres + st.nCg, st.nGmres, st.nCg, st.nCpu,", "st.nGmres + st.nCg, st.nCg, st.nGmres, st.nCpu,"),
 ('summary: the total without the CG solves', S, "st.nGmres + st.nCg, st.nGmres, st.nCg, st.nCpu,", "st.nGmres, st.nGmres, st.nCg, st.nCpu,"),
 ('summary: the seconds of the other processes are not collected', S,
  "  if (profile.timed && st.nTasks > 1) {\n    MPI_Reduce(", "  if (false) {\n    MPI_Reduce("),
 ('summary: the profile is printed without being asked for', S,
  "  if (profile.timed) {\n    const char* name[Profile::nClasses]", "  if (true) {\n    const char* name[Profile::nClasses]"),
 ('finalize: the switches are kept when no device was used', S,
  "  if (!st.solver) {\n    st = State();\n    return;\n  }\n  run_guarded([&] {\n    summary(st);", "  if (!st.solver) {\n    return;\n  }\n  run_guarded([&] {\n    summary(st);"),
 ('finalize: the switches and the counts are kept after a device was used', S, "    st = State();\n    solver->release();", "    solver->release();"),
 ('finalize: no summary', S, "    summary(st);\n", ""),
 ('guarded: the error loses the name of the process', S,
  'const std::string text = "[fsils_dev] " + process_name() + ": " + e.what();', 'const std::string text = std::string("[fsils_dev] ") + e.what();'),
 ('guarded: the error is not written to stderr', S, '    say_stderr(text);\n', ''),
 ('say_stderr: a line goes to stderr in two pieces, the text and the end of the line', S,
  '    std::fputs((line + "\\n").c_str(), stderr);\n', '    std::fputs(line.c_str(), stderr);\n    std::fputs("\\n", stderr);\n'),
 ('say_stderr: without the memory for the line with its end, nothing is written', S,
  '  } catch (...) {\n    std::fputs(line.c_str(), stderr);\n    std::fputs("\\n", stderr);\n  }\n', '  } catch (...) {\n  }\n'),
 ('say_stderr: without the memory for the line with its end, the end of the line is not written', S,
  '    std::fputs(line.c_str(), stderr);\n    std::fputs("\\n", stderr);\n  }\n', '    std::fputs(line.c_str(), stderr);\n  }\n'),
 ('say_stderr: memory that runs out leaves it as an exception', S,
  '  try {\n    std::fputs((line + "\\n").c_str(), stderr);\n  } catch (...) {\n    std::fputs(line.c_str(), stderr);\n'
  '    std::fputs("\\n", stderr);\n  }\n', '  std::fputs((line + "\\n").c_str(), stderr);\n'),
 ('guarded: an error of the linear system gets the name of the process', S,
  "  } catch (const SolverError&) {\n    throw;\n  } catch (const SaidError&) {", "  } catch (const SaidError&) {"),
 ('guarded: an error that was said already is said again, with the name of the process once more', S,
  "  } catch (const SaidError&) {\n    throw;\n  } catch (const std::exception& e) {", "  } catch (const std::exception& e) {"),
 ('process_name: the rank is one too large', S,
  'return "rank " + std::to_string(rank) + " of "', 'return "rank " + std::to_string(rank + 1) + " of "'),
 ('solve: what the device solver did is not reported to fsils_solve', S,
  "  run_guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });\n  return solved;",
  "  run_guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });\n  return false;"),
 ('invalidate: the device solver of FSILS keeps the copy', S,
  "  if (!st.solver) {\n    return;\n  }\n  run_guarded([&] { st.solver->invalidate(lhs); });", "  if (!st.solver) {\n    return;\n  }"),
 ('solve.cpp: the CPU solver runs after the device solver', 'solve.cpp', "  if (!on_device) switch (ls.LS_type) {", "  switch (ls.LS_type) {"),
 ('solve.cpp: the device solver is never asked', 'solve.cpp',
  "  const bool on_device = fsils_dev::solve(lhs, ls, dof, Val, R);", "  const bool on_device = false;"),
 ('lhs.cpp: fsils_lhs_free keeps the device copy', 'lhs.cpp',
  "  // The device solver keeps a copy of the structure of an lhs.\n  fsils_dev::invalidate(lhs);\n", ""),
 ('lhs.cpp: fsils_lhs_create keeps the device copy', 'lhs.cpp',
  "  // A device copy of what this lhs held before is stale from here on.\n  fsils_dev::invalidate(lhs);\n", ""),

 # --- added later; at the end, so that the numbers of the defects above stay what they were
 ('~System: memory that runs out inside the release itself is not said', S,
  "    try {\n      release();\n    } catch (const std::exception& e) {", "    try {\n      release();\n    } catch (const std::runtime_error& e) {"),
 ('agree: without the memory for its line, a process that could not read its switches leaves before the comparison', S,
  '    try {\n      said = "[fsils_dev] " + process_name() + ": " + problem;\n      say_stderr(said);\n    } catch (...) {\n'
  '      said.clear();\n    }\n',
  '    said = "[fsils_dev] " + process_name() + ": " + problem;\n    say_stderr(said);\n'),
 ('agree: without the memory for its line, a process that could not read its switches never says what is wrong', S,
  '    if (said.empty()) {\n      throw std::runtime_error(problem);\n    }\n    throw SaidError(said);\n',
  '    if (said.empty()) {\n      throw SaidError(problem);\n    }\n    throw SaidError(said);\n'),
 ('solve: memory is asked for before the switches are compared (a std::function for the call)', S,
  "  run_guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });\n  return solved;",
  "  guarded([&] { solved = solve_inner(st, lhs, ls, dof, Val, R); });\n  return solved;"),
 ('dispatch: a process that cannot read its switches asks for memory before the comparison (a copy of the reason)', S,
  "    } catch (const std::exception& e) {\n      agree(Config(), e.what(), lhs.commu);\n    }\n",
  "    } catch (const std::exception& e) {\n      const std::string problem = std::string(\"\") + e.what();\n"
  "      agree(Config(), problem.c_str(), lhs.commu);\n    }\n"),
 # The place of a process among those that see the same devices, the
 # devices of all processes, and the line of a destructor that has no
 # memory for its line. Not in the list, because the host back end cannot
 # show them (it sees no devices, it has none, and its line names no
 # place): start() placing a process by the devices it sees, telling the
 # back end how many processes the node has, and giving
 # devices_of_processes the device of the back end. 'fsils_dev_test
 # --backend cuda' checks those three.
 ('~System: without the memory for its line, nothing is said', S,
  '    std::fputs("[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)\\n", stderr);\n    std::fflush(stderr);\n', ''),
 ('~System: the line that needs no memory is put together in memory', S,
  '    std::fputs("[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)\\n", stderr);\n',
  '    std::fputs((std::string("[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)") + "\\n").c_str(), stderr);\n'),
 ('~System: the line that needs no memory has no end of line', S, '[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)\\n", stderr);', '[fsils_dev] an error while a device copy of an FSILS matrix was destroyed (no memory, or no text, to say which)", stderr);'),
 ('place_among_same: the rank counts the processes after this one', S, "      rank += (p < me) ? 1 : 0;", "      rank += (p > me) ? 1 : 0;"),
 ('place_among_same: this process counts itself in its rank', S, "      rank += (p < me) ? 1 : 0;", "      rank += (p <= me) ? 1 : 0;"),
 ('place_among_same: keys of one length count as the same', S,
  "    if (lengths[static_cast<size_t>(p)] == mine\n        && std::memcmp(&keys[static_cast<size_t>(starts[static_cast<size_t>(p)])], key.data(), key.size()) == 0) {",
  "    if (lengths[static_cast<size_t>(p)] == mine) {"),
 ('place_among_same: a key that begins with the key of this process counts as the same', S,
  "    if (lengths[static_cast<size_t>(p)] == mine\n        && std::memcmp(", "    if (lengths[static_cast<size_t>(p)] >= mine\n        && std::memcmp("),
 ('place_among_same: every key is compared with the first', S,
  "std::memcmp(&keys[static_cast<size_t>(starts[static_cast<size_t>(p)])], key.data(), key.size()) == 0",
  "std::memcmp(&keys[0], key.data(), key.size()) == 0"),
 ('place_among_same: the number is that of all processes', S,
  "      rank += (p < me) ? 1 : 0;\n      size++;\n    }\n  }\n}", "      rank += (p < me) ? 1 : 0;\n    }\n    size++;\n  }\n}"),
 ('place_among_same: the characters of the keys are not exchanged', S,
  "  MPI_Allgatherv(key.data(), mine, MPI_CHAR, keys.data(), lengths.data(), starts.data(), MPI_CHAR, comm);\n", ""),
 ('place_among_same: the lengths of the keys are not exchanged', S,
  "  MPI_Allgather(&mine, 1, MPI_INT, lengths.data(), 1, MPI_INT, comm);\n", ""),
 ('start: a process does not look for its place among those of its node', S,
  "  place_among_same(node, seen, options.local_rank, options.local_size);\n", ""),
 ('start: a process looks for its place among all processes of the run', S,
  "  place_among_same(node, seen, options.local_rank, options.local_size);\n",
  "  place_among_same(lhs.commu.comm, seen, options.local_rank, options.local_size);\n"),
 ('start: process 0 does not learn the devices of the other processes', S,
  "  st.devices = devices_of_processes(lhs.commu.comm, node_name(), st.backend->device());\n", ""),
 ('devices_of_processes: the lines are made although no process has a device', S, "  if (!any) {\n    return \"\";\n  }\n", ""),
 ('devices_of_processes: every process counts as a node of its own', S,
  "    while (a < nodes.size() && nodes[a] != itsNode) {", "    while (a < nodes.size()) {"),
 ('devices_of_processes: every process counts as having a device of its own', S,
  "    while (d < devices[a].size() && devices[a][d] != itsDevice) {", "    while (d < devices[a].size()) {"),
 ('devices_of_processes: the devices of all nodes are listed with the first node', S,
  "    if (a == nodes.size()) {\n      nodes.push_back(itsNode);", "    if (a == nodes.size() && nodes.empty()) {\n      nodes.push_back(itsNode);"),
 ('devices_of_processes: a run of ranks is written rank by rank', S,
  "        while (last + 1 < r.size() && r[last + 1] == r[last] + 1) {", "        while (false) {"),
 ('devices_of_processes: ranks that do not follow one another are written as a run', S,
  "        while (last + 1 < r.size() && r[last + 1] == r[last] + 1) {", "        while (last + 1 < r.size()) {"),
 ('devices_of_processes: a run is written as its first rank only', S,
  '((last > k) ? "-" + std::to_string(r[last]) : "");', 'std::string("");'),
 ('devices_of_processes: "processes" also for one process', S, '+ ((r.size() > 1) ? "es " : " ") + list;', '+ "es " + list;'),
 ('devices_of_processes: a process without a device is listed under an empty name', S,
  '(devices[a][d].empty() ? "no device" : "device " + devices[a][d])', '("device " + devices[a][d])'),
 ('devices_of_processes: the device of a process is read where its node is written', S,
  "static_cast<size_t>(p) + nodeChars];", "static_cast<size_t>(p)];"),
 ('devices_of_processes: process 0 is left out', S, "  bool any = false;\n  for (int p = 0; p < n; p++) {", "  bool any = false;\n  for (int p = 1; p < n; p++) {"),
 ('devices_of_processes: the name of a node is cut after 95 characters', S,
  '  std::snprintf(mine, nodeChars, "%s", node.c_str());', '  std::snprintf(mine, 96, "%s", node.c_str());'),
 ('devices_of_processes: of a device 31 characters count', S,
  '  std::snprintf(mine + nodeChars, deviceChars, "%s", device.c_str());', '  std::snprintf(mine + nodeChars, 32, "%s", device.c_str());'),
 ('devices_of_processes: every process gets the lines', S,
  "  MPI_Gather(mine, record, MPI_CHAR, all.data(), record, MPI_CHAR, 0, comm);\n  if (me != 0) {\n    return \"\";\n  }\n",
  "  MPI_Gather(mine, record, MPI_CHAR, all.data(), record, MPI_CHAR, 0, comm);\n  if (me != 0) {\n    return \"[fsils_dev] On \" + node + \"\\n\";\n  }\n"),
 ('devices_of_processes: the lines have no end', S, '    text += "\\n";\n  }\n  return text;\n}', '  }\n  return text;\n}'),
 ('devices_of_processes: the nodes are separated by a semicolon, not listed line by line', S,
  '    text += "[fsils_dev] On " + nodes[a] + ": ";', '    text += std::string((a > 0) ? "; " : "[fsils_dev] ") + "On " + nodes[a] + ": ";'),
]


def fail(text):
    print('mutate_solver.py: ' + text, file=sys.stderr)
    sys.exit(2)


def read_flags(build, target):
    """The compile command of a target without its source, and the extra
    options CMake gives single sources of it (by the name of the source)."""
    path = os.path.join(build, target, 'flags.make')
    if not os.path.isfile(path):
        fail('no ' + path + ': BUILD_DIR is not a build directory with the FSILS library and its test program')
    txt = open(path).read()

    def get(key):
        m = re.search(r'^%s = (.*)$' % key, txt, re.M)
        return m.group(1).strip() if m else ''

    compiler = re.search(r'^# compile CXX with (\S+)', txt, re.M)
    command = [compiler.group(1) if compiler else 'c++'] + shlex.split(get('CXX_DEFINES')) + shlex.split(get('CXX_FLAGS'))
    extra = {}
    for m in re.finditer(r'^# Custom options: \S*?\.dir/(\S+)\.o_OPTIONS = (.*)$', txt, re.M):
        extra[m.group(1)] = shlex.split(m.group(2))
    return command, shlex.split(get('CXX_INCLUDES')), extra


def read_link(build):
    """The link line of the test program: its words before the objects of
    the test sources that are compiled here, the other objects, and the
    words that follow (the library comes first among them)."""
    cwd = os.path.join(build, 'Source', 'linear_solver')
    path = os.path.join(build, TEST_TARGET, 'link.txt')
    if not os.path.isfile(path):
        fail('no ' + path)
    words = shlex.split(open(path).read())
    head, objects, tail = [], [], []
    skip = False
    for w in words:
        if skip:
            skip = False
            continue
        if w == '-o':
            skip = True
            continue
        if w.endswith('.o'):
            if not any(w.endswith(src + '.o') for src in TEST_SOURCES):
                objects.append(os.path.normpath(os.path.join(cwd, w)))
        elif w.endswith('.a') or w.endswith('.so') or objects or tail:
            tail.append(os.path.normpath(os.path.join(cwd, w)) if (w.endswith('.a') and not os.path.isabs(w)) else w)
        else:
            head.append(w)
    for o in objects + [t for t in tail if t.endswith('.a')]:
        if not os.path.isfile(o):
            fail(o + ' of the link line of the test program does not exist: build the target fsils_dev_test in BUILD_DIR first')
    return head, objects, tail


def run(command, cwd=None):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def first_error(text):
    lines = [l for l in text.strip().split('\n') if 'error' in l]
    return (lines[0] if lines else text.strip()[-300:])[:300]


def run_test(launcher, exe, np_, limit, quiet):
    """One run of the solver part of the test. Returns (verdict, detail,
    seconds, longest silence); the verdict is None when the run passed."""
    command = launcher + ['-np', str(np_), exe, '--only', 'solver', '--verbose']
    start = time.time()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    parts = {'out': [], 'err': []}
    state = {'last': start, 'silence': 0.0}

    def pump(stream, into):
        while True:
            chunk = stream.read1(1 << 16)
            if not chunk:
                break
            now = time.time()
            state['silence'] = max(state['silence'], now - state['last'])
            state['last'] = now
            into.append(chunk)

    threads = [threading.Thread(target=pump, args=(proc.stdout, parts['out']), daemon=True),
               threading.Thread(target=pump, args=(proc.stderr, parts['err']), daemon=True)]
    for t in threads:
        t.start()

    hangs = None
    while True:
        try:
            proc.wait(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.time()
        if now - state['last'] > quiet:
            hangs = 'the program hangs: it wrote nothing for %d s' % quiet
        elif now - start > limit:
            hangs = 'the program does not end within %d s' % limit
        if hangs:
            # The launcher takes its processes down when it is asked to end;
            # what is left of this executable afterwards is ended by its path.
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                proc.wait()
            subprocess.run(['pkill', '-KILL', '-f', '^' + re.escape(exe) + ' '], capture_output=True)
            break
    for t in threads:
        t.join(timeout=20)
    seconds = time.time() - start
    out = b''.join(parts['out']).decode(errors='replace')
    err = b''.join(parts['err']).decode(errors='replace')

    fails = [l for l in out.split('\n') if l.startswith('FAIL') or l.startswith('ERROR')]
    nFail = len([l for l in fails if l.startswith('FAIL')])
    first = fails[0][:300] if fails else ''
    if hangs:
        return hangs + (' (%d check(s) failed before)' % nFail if nFail else ''), first, seconds, state['silence']
    if proc.returncode == 0:
        return None, '', seconds, state['silence']
    if fails:
        how = '%d check(s) fail' % nFail + (', then the program stops with an error' if nFail < len(fails) else '')
        return how, first, seconds, state['silence']
    lines = [l for l in err.strip().split('\n') if l.strip()]
    return 'the program died (status %d)' % proc.returncode, (lines[0][:300] if lines else ''), seconds, state['silence']


def main():
    args = sys.argv[1:]
    timeout = 900
    quiet = 60
    nps = [1, 2, 4]
    launcher = None
    listing = check_only = False
    positional = []
    while args:
        a = args.pop(0)
        if a == '--list':
            listing = True
        elif a == '--check':
            check_only = True
        elif a in ('--timeout', '--quiet', '--np', '--mpirun'):
            if not args:
                fail(a + ' needs a value')
            value = args.pop(0)
            if a == '--timeout':
                timeout = int(value)
            elif a == '--quiet':
                quiet = int(value)
            elif a == '--np':
                nps = [int(n) for n in value.split()]
            else:
                launcher = shlex.split(value)
        elif a in ('-h', '--help'):
            print(__doc__)
            return
        elif a.startswith('--'):
            fail('unknown option ' + a)
        else:
            positional.append(a)

    if listing:
        for i, (name, fn, old, new) in enumerate(M):
            print('%3d  %-12s %s' % (i, os.path.basename(fn), name))
        return
    if len(positional) < 3:
        print(__doc__)
        sys.exit(2)
    source, build, work = [os.path.abspath(p) for p in positional[:3]]
    only = set()
    for p in positional[3:]:
        if not p.isdigit() or int(p) >= len(M):
            fail("'%s' is not the number of a defect (0 to %d)" % (p, len(M) - 1))
        only.add(int(p))
    ls_src = os.path.join(source, 'linear_solver')
    if not os.path.isfile(os.path.join(ls_src, S)):
        fail('no ' + os.path.join(ls_src, S) + ': SOURCE_DIR is not Code/Source of a tree with the device solver')
    if launcher is None:
        launcher = ['mpirun', '--oversubscribe'] + (['--allow-run-as-root'] if os.geteuid() == 0 else [])

    # The copy the defects are put into, and the text of every file as it is.
    ls = os.path.join(work, 'linear_solver')
    os.makedirs(work, exist_ok=True)
    shutil.rmtree(ls, ignore_errors=True)
    shutil.copytree(ls_src, ls)
    pristine = {}
    for fn in sorted(set(m[1] for m in M)):
        pristine[fn] = open(os.path.join(ls, fn)).read()

    selected = [i for i in range(len(M)) if not only or i in only or i == 0]
    applies = {}
    for i in selected:
        name, fn, old, new = M[i]
        applies[i] = (old == '' and new == '') or pristine[fn].count(old) == 1
    if check_only:
        bad = [i for i in selected if not applies[i]]
        for i in bad:
            print('[%3d] MUTATION DID NOT APPLY (%d matches) | %s' % (i, pristine[M[i][1]].count(M[i][2]), M[i][0]))
        print('%d of %d defects apply' % (len(selected) - 1 - len(bad), len(selected) - 1))
        sys.exit(1 if bad else 0)

    lib_command, lib_includes, lib_extra = read_flags(build, LIBRARY_TARGET)
    test_command, test_includes, test_extra = read_flags(build, TEST_TARGET)
    head, objects, tail = read_link(build)
    own = ['-I' + ls, '-I' + os.path.join(ls, 'device')]

    # The objects in BUILD_DIR are taken as they are. Say so when a source
    # of the library is newer than the library: its defects would be tried
    # against objects of another version.
    library = [t for t in tail if t.endswith('.a')]
    if library:
        newest = max(os.path.getmtime(os.path.join(d, f)) for d, _, files in os.walk(ls_src) for f in files
                     if f.endswith(('.cpp', '.h', '.hpp')) and not f.startswith('fsils_dev_test'))
        if newest > os.path.getmtime(library[0]):
            print('WARNING: a source below %s is newer than %s; the library may not be what these sources give' % (ls_src, library[0]), flush=True)

    # The test program, from the copy.
    test_objects = []
    for src in TEST_SOURCES:
        obj = os.path.join(work, os.path.basename(src) + '.o')
        b = run(test_command + test_extra.get(src, []) + own + test_includes + ['-c', os.path.join(ls, src), '-o', obj])
        if b.returncode != 0:
            fail('the test program does not compile: ' + src + ': ' + first_error(b.stderr))
        test_objects.append(obj)

    exe = os.path.join(work, 'fsils_dev_test_mutant')
    mut = os.path.join(work, 'mutant.o')
    results = []

    def report(i, verdict, detail=''):
        results.append((i, M[i][0], verdict, detail))
        print('[%3d] %s | %s%s' % (i, verdict, M[i][0], (' | ' + detail) if detail else ''), flush=True)

    for i in selected:
        name, fn, old, new = M[i]
        if not applies[i]:
            report(i, 'MUTATION DID NOT APPLY (%d matches)' % pristine[fn].count(old))
            continue
        path = os.path.join(ls, fn)
        open(path, 'w').write(pristine[fn].replace(old, new) if old else pristine[fn])
        b = run(lib_command + lib_extra.get(fn, []) + own + lib_includes + ['-c', path, '-o', mut])
        open(path, 'w').write(pristine[fn])
        if b.returncode != 0:
            report(i, 'does not compile', first_error(b.stderr))
            continue
        b = run(head + test_objects + objects + [mut] + tail + ['-o', exe])
        if b.returncode != 0:
            report(i, 'does not link', first_error(b.stderr))
            continue

        verdict = None
        took = []
        for n in nps:
            how, detail, seconds, silence = run_test(launcher, exe, n, timeout, quiet)
            if how is not None:
                verdict = ('detected on %d process(es): %s' % (n, how), detail)
                break
            took.append('%d: %.0f s, longest silence %.0f s' % (n, seconds, silence))
        if i == 0:
            if verdict is not None:
                report(i, 'THE TEST DOES NOT PASS WITHOUT A DEFECT, ' + verdict[0], verdict[1])
                fail('the run without a defect has to pass before defects are tried')
            report(i, 'passes (processes: seconds) ' + '; '.join(took))
        elif verdict is not None:
            report(i, verdict[0], verdict[1])
        else:
            report(i, 'NOT DETECTED')

    real = [r for r in results if r[0] != 0]
    missed = [r for r in real if not r[2].startswith('detected on')]
    print()
    print('%d defects, %d detected, %d not detected or not tried' % (len(real), len(real) - len(missed), len(missed)))
    for r in missed:
        print('  [%3d] %s | %s%s' % (r[0], r[2], r[1], (' | ' + r[3]) if r[3] else ''))
    sys.exit(1 if missed else 0)


main()

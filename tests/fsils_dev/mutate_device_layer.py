#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
# SPDX-License-Identifier: BSD-3-Clause
"""Mutation run for the device layer of the FSILS device solver.

The device layer is Code/Source/linear_solver/device: the loop bodies
(fsils_dev_kernels.h), the logic of a back end (fsils_dev_backend.h) and the
host runtime (fsils_dev_host.cpp). Part 1 of the test program
(fsils_dev_test_backend.cpp) is supposed to notice when one of them is wrong.
This script measures that: it puts ONE deliberate defect at a time into a
scratch copy of the sources, builds the test program and runs part 1 on one
process.

A defect is 'detected' when the test program
  - reports a failed check that it does not report without the defect, or
  - does not reach its last line (it died, or it was stopped by an error), or
  - does not end within the time limit.
The checks that fail without any defect (the run without a defect comes
first and is printed) do not count. A defect that is not detected is a hole
in the tests.

Each defect is a textual replacement in one file. A text that does not
occur exactly once in its file is reported as 'MUTATION DID NOT APPLY': the
source has changed and the entry has to be brought up to date.

The build is the one of the test program by hand:

    g++    -std=c++17 -O2 -ffp-contract=off -c fsils_dev_host.cpp -o host.o
    mpicxx -std=c++17 -O2 -ffp-contract=off -c fsils_dev_test.cpp -o test.o
    mpicxx -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -c fsils_dev_test_backend.cpp -o test_backend.o
    mpicxx -std=c++17 -O2 -ffp-contract=off -c stub_solver.cpp -o stub_solver.o   (an empty part 2, and an
        empty find_place(): the one process of the run is rank 0 of 1 on its node)
    mpicxx test.o test_backend.o stub_solver.o host.o -o test_backend

An object file whose source does not include the changed file is taken from
the build without a defect instead of being compiled again.

Usage:

    mutate_device_layer.py [SOURCE_DIR] [WORK_DIR] [--jobs N] [--only I ...] [--match TEXT]

SOURCE_DIR is the directory of the device layer (default: the one of the
repository this script lies in), WORK_DIR a scratch directory (default: a
new temporary directory, removed at the end). Nothing is written to
SOURCE_DIR. The exit status is 0 when every defect was detected.
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

K = 'fsils_dev_kernels.h'
B = 'fsils_dev_backend.h'
H = 'fsils_dev_host.cpp'

FLAGS = '-std=c++17 -O2 -ffp-contract=off'

# The translation units of the test program: object file, source file,
# compiler and flags.
UNITS = [
    ('host.o', 'fsils_dev_host.cpp', 'g++', FLAGS),
    ('test.o', 'fsils_dev_test.cpp', 'mpicxx', FLAGS),
    ('test_backend.o', 'fsils_dev_test_backend.cpp', 'mpicxx', FLAGS + ' -Wall -Wextra'),
]
STUB = '#include "fsils_dev_test.h"\nnamespace fsils_dev_test { void run_solver_tests() {} void find_place() {} }\n'

# The defects: (what is wrong, file, text in the file, text with the defect).
MUTATIONS = [
    #
    # fsils_dev_kernels.h: the three templates
    #
    ('for_thread does not stop at the end of the range', K,
     "  if (t < n) {\n    f(t);\n  }",
     "  if (t <= n) {\n    f(t);\n  }"),
    ('for_thread computes its entry in 32 bits', K,
     "  const size_t t = block * threads + thread;\n  if (t < n) {",
     "  const size_t t = static_cast<unsigned>(block * threads + thread);\n  if (t < n) {"),
    ('reduce_thread_sum: the segment is the block number', K,
     "const size_t seg = block / segBlocks;",
     "const size_t seg = block;"),
    ('reduce_thread_sum: first term from the block number of the whole grid', K,
     "const size_t first = (block % segBlocks) * threads + thread;",
     "const size_t first = block * threads + thread;"),
    ('reduce_thread_sum: stride of one block only', K,
     "const size_t stride = segBlocks * threads;",
     "const size_t stride = threads;"),
    ('reduce_tree_step pairs with the wrong partner', K,
     "sums[thread] = sums[thread] + sums[thread + width];",
     "sums[thread] = sums[thread] + sums[width];"),
    ('reduce_tree_step: the thread at the width adds as well', K,
     "  if (thread < width) {\n    sums[thread]",
     "  if (thread <= width) {\n    sums[thread]"),
    ('a block has 128 threads instead of 256', K,
     "enum : unsigned { BLOCK_THREADS = 256 };",
     "enum : unsigned { BLOCK_THREADS = 128 };"),
    #
    # fsils_dev_kernels.h: SpMV
    #
    ('SpmvBsr4 stops one block early', K,
     "    for (int j = rp[2*i]; j <= last; j++) {\n      const double* k = K + 16",
     "    for (int j = rp[2*i]; j < last; j++) {\n      const double* k = K + 16"),
    ('SpmvBsr4 block offset computed in 32 bits', K,
     "const double* k = K + 16 * static_cast<size_t>(j);",
     "const double* k = K + 16u * static_cast<unsigned>(j);"),
    ('SpmvBsr4 column offset computed in 32 bits', K,
     "const double* x = U + 4 * static_cast<size_t>(cp[j]);",
     "const double* x = U + 4u * static_cast<unsigned>(cp[j]);"),
    ('SpmvBsr4 takes one coefficient times the wrong unknown', K,
     "s1 = s1 + k[4]  * x[0] + k[5]  * x[1] + k[6]  * x[2] + k[7]  * x[3];",
     "s1 = s1 + k[4]  * x[0] + k[5]  * x[1] + k[6]  * x[2] + k[7]  * x[2];"),
    ('SpmvBsr4 adds the products of a block before it adds them to the row', K,
     "s3 = s3 + k[12] * x[0] + k[13] * x[1] + k[14] * x[2] + k[15] * x[3];",
     "s3 = s3 + (k[12] * x[0] + k[13] * x[1] + k[14] * x[2] + k[15] * x[3]);"),
    ('SpmvBsr3 adds two products in the other order', K,
     "s0 = s0 + k[0] * x[0] + k[1] * x[1] + k[2] * x[2];",
     "s0 = s0 + k[0] * x[0] + (k[1] * x[1] + k[2] * x[2]);"),
    ('SpmvBsr3 row offset computed in 32 bits', K,
     "double* y = KU + 3 * i;",
     "double* y = KU + static_cast<unsigned>(3 * i);"),
    ('SpmvBsr3 takes the end of a row from the start of the next row', K,
     "    const int last = rp[2*i + 1];\n    for (int j = rp[2*i]; j <= last; j++) {\n      const double* k = K + 9",
     "    const int last = rp[2*i + 2] - 1;\n    for (int j = rp[2*i]; j <= last; j++) {\n      const double* k = K + 9"),
    #
    # fsils_dev_kernels.h: element-wise
    #
    ('Axpy index computed in 32 bits', K,
     "y[t] = y[t] + a * x[t];",
     "y[t] = y[t] + a * x[static_cast<unsigned>(t)];"),
    ('Div multiplies with the reciprocal', K,
     "x[t] = x[t] / a;",
     "x[t] = x[t] * (1.0 / a);"),
    ('SubRev subtracts the other way round', K,
     "u[t] = r[t] - u[t];",
     "u[t] = u[t] - r[t];"),
    ('Maxpy adds the sum of the terms at once', K,
     "    double s = w[t];\n    for (size_t j = 0; j < count; j++) {\n      s = s + coef[j] * U[j * len + t];\n    }\n    w[t] = s;",
     "    double s = 0.0;\n    for (size_t j = 0; j < count; j++) {\n      s = s + coef[j] * U[j * len + t];\n    }\n    w[t] = w[t] + s;"),
    ('Maxpy index computed in 32 bits', K,
     "s = s + coef[j] * U[j * len + t];",
     "s = s + coef[j] * U[static_cast<unsigned>(j * len + t)];"),
    ('Maxpy adds its vectors in descending order', K,
     "    for (size_t j = 0; j < count; j++) {\n      s = s + coef[j] * U[j * len + t];\n    }",
     "    for (size_t j = count; j-- > 0;) {\n      s = s + coef[j] * U[j * len + t];\n    }"),
    #
    # fsils_dev_kernels.h: reductions
    #
    ('Dot reads one term too many', K,
     "    for (size_t t = first; t < n; t += stride) {\n      s = s + u[t] * v[t];",
     "    for (size_t t = first; t <= n; t += stride) {\n      s = s + u[t] * v[t];"),
    ('Mdot steps through the vectors with the owned length', K,
     "const double* u = U + j * len;",
     "const double* u = U + j * n;"),
    ('BcGather starts every face at entry 0', K,
     "for (size_t e = off[f] + first; e < end; e += stride) {",
     "for (size_t e = first; e < end; e += stride) {"),
    ('BcGather reads one entry of the next face', K,
     "const size_t end = off[f+1];",
     "const size_t end = off[f+1] + 1;"),
    ('BcGather finds the values of an entry with the unknowns per node', K,
     "s = s + val[ncomp * e + i] * X[dof * Ac + i];",
     "s = s + val[dof * e + i] * X[dof * Ac + i];"),
    ('BcGather finds the unknowns of a node with the components', K,
     "s = s + val[ncomp * e + i] * X[dof * Ac + i];",
     "s = s + val[ncomp * e + i] * X[ncomp * Ac + i];"),
    ('BcGather adds the products of an entry at once', K,
     "      for (size_t i = 0; i < ncomp; i++) {\n        s = s + val[ncomp * e + i] * X[dof * Ac + i];\n      }",
     "      double p = 0.0;\n      for (size_t i = 0; i < ncomp; i++) {\n        p = p + val[ncomp * e + i] * X[dof * Ac + i];\n      }\n      s = s + p;"),
    ('BcGather entry offset computed in 32 bits', K,
     "s = s + val[ncomp * e + i] * X[dof * Ac + i];",
     "s = s + val[static_cast<unsigned>(ncomp * e) + i] * X[dof * Ac + i];"),
    #
    # fsils_dev_kernels.h: scatter and halo
    #
    ('BcScatter takes the two products from the right', K,
     "Y[dof * Ac + i] = Y[dof * Ac + i] + val[ncomp * e + i] * coef[f] * S[f];",
     "Y[dof * Ac + i] = Y[dof * Ac + i] + val[ncomp * e + i] * (coef[f] * S[f]);"),
    ('BcScatter updates all unknowns of a node', K,
     "    for (size_t i = 0; i < ncomp; i++) {\n      Y[dof * Ac + i]",
     "    for (size_t i = 0; i < dof; i++) {\n      Y[dof * Ac + i]"),
    ('BcScatter uses the face of the entry before', K,
     "const size_t f = face[e];",
     "const size_t f = face[e > 0 ? e - 1 : 0];"),
    ('BcScatter finds the values of an entry with the unknowns per node', K,
     "+ val[ncomp * e + i] * coef[f] * S[f];",
     "+ val[dof * e + i] * coef[f] * S[f];"),
    ('HaloPack copies the first unknown only', K,
     "buf[dof * p + l] = X[dof * k + l];",
     "buf[dof * p + l] = X[dof * k];"),
    ('HaloPack node offset computed in 32 bits', K,
     "buf[dof * p + l] = X[dof * k + l];",
     "buf[dof * p + l] = X[static_cast<unsigned>(dof * k) + l];"),
    ('HaloUnpackAdd adds the contributions in descending order', K,
     "    for (int q = off[h]; q < last; q++) {",
     "    for (int q = last - 1; q >= off[h]; q--) {"),
    ('HaloUnpackAdd leaves out the first position of a node', K,
     "    for (int q = off[h]; q < last; q++) {",
     "    for (int q = off[h] + 1; q < last; q++) {"),
    ('HaloUnpackAdd buffer offset computed in 32 bits', K,
     "X[dof * k + l] = X[dof * k + l] + buf[dof * p + l];",
     "X[dof * k + l] = X[dof * k + l] + buf[static_cast<unsigned>(dof * p) + l];"),
    #
    # fsils_dev_backend.h: the free functions
    #
    ('checked_mul lets a product wrap around', B,
     "  if (a != 0 && b > SIZE_MAX / a) {",
     "  if (false) {"),
    ('launch_blocks drops the last, partial block', B,
     "const size_t blocks = n / BLOCK_THREADS + (n % BLOCK_THREADS != 0 ? 1 : 0);\n  if (blocks > MAX_GRID_BLOCKS) {",
     "const size_t blocks = n / BLOCK_THREADS;\n  if (blocks > MAX_GRID_BLOCKS) {"),
    ('launch_blocks accepts any number of blocks', B,
     "  if (blocks > MAX_GRID_BLOCKS) {\n    throw std::runtime_error(refusal_head(who, what) + \"a launch over \"",
     "  if (false) {\n    throw std::runtime_error(refusal_head(who, what) + \"a launch over \""),
    ('a grid may have 2^31 blocks', B,
     "enum : size_t { MAX_GRID_BLOCKS = 2147483647 };",
     "enum : size_t { MAX_GRID_BLOCKS = 2147483648 };"),
    ('one block per 2048 terms of a segment instead of 4096', B,
     "REDUCE_BLOCK_TERMS = 16 * BLOCK_THREADS,",
     "REDUCE_BLOCK_TERMS = 8 * BLOCK_THREADS,"),
    ('at most 256 blocks per segment instead of 512', B,
     "REDUCE_MAX_SEG_BLOCKS = 512 };",
     "REDUCE_MAX_SEG_BLOCKS = 256 };"),
    ('device_reduce_grid has no block for the last terms of a segment', B,
     "size_t segBlocks = segLen / REDUCE_BLOCK_TERMS + (segLen % REDUCE_BLOCK_TERMS != 0 ? 1 : 0);",
     "size_t segBlocks = segLen / REDUCE_BLOCK_TERMS;"),
    ('device_reduce_grid does not limit the blocks of a segment', B,
     "  if (segBlocks > REDUCE_MAX_SEG_BLOCKS) {\n    segBlocks = REDUCE_MAX_SEG_BLOCKS;\n  }\n",
     ""),
    ('reduce_blocks accepts any number of blocks', B,
     "  if (blocks > MAX_GRID_BLOCKS) {\n    throw std::runtime_error(refusal_head(who, what) + \"a reduction over \"",
     "  if (false) {\n    throw std::runtime_error(refusal_head(who, what) + \"a reduction over \""),
    ('combine_partials adds the blocks in descending order', B,
     "    double sum = partial[s * segBlocks];\n    for (size_t b = 1; b < segBlocks; b++) {\n      sum = sum + partial[s * segBlocks + b];\n    }",
     "    double sum = partial[s * segBlocks + segBlocks - 1];\n    for (size_t b = 1; b < segBlocks; b++) {\n      sum = sum + partial[s * segBlocks + segBlocks - 1 - b];\n    }"),
    ('select_device spreads the processes one by one, not in blocks', B,
     "return static_cast<int>(static_cast<long long>(o.local_rank) * ndev / o.local_size);",
     "return o.local_rank % ndev;"),
    ('select_device accepts the device after the last', B,
     "    if (o.device_id >= ndev) {",
     "    if (o.device_id > ndev) {"),
    ('select_device accepts a node without devices', B,
     "  if (ndev < 1) {",
     "  if (ndev < 0) {"),
    ('select_device takes any negative device id as a request to choose', B,
     "  if (o.device_id != -1) {",
     "  if (false) {"),
    ('select_device accepts a local rank equal to the number of local processes', B,
     "o.local_rank < 0 || o.local_rank >= o.local_size) {",
     "o.local_rank < 0 || o.local_rank > o.local_size) {"),
    ('select_device multiplies rank and devices in 32 bits', B,
     "return static_cast<int>(static_cast<long long>(o.local_rank) * ndev / o.local_size);",
     "return static_cast<int>(static_cast<unsigned>(o.local_rank) * ndev / o.local_size);"),
    ('cuda_init_context takes device 0 for no device', B,
     "  if (id < 0) {\n    return \"no CUDA device can be used\" + who;",
     "  if (id <= 0) {\n    return \"no CUDA device can be used\" + who;"),
    ('cuda_device_line prints the total memory as the free memory', B,
     "identity + \"), \" + format_bytes(freeBytes) + \" of \"",
     "identity + \"), \" + format_bytes(totalBytes) + \" of \""),
    ('format_bytes changes the unit one step late', B,
     "while (v >= 1024.0 && u < 4) {",
     "while (v > 1024.0 && u < 4) {"),
    ('format_bytes has no unit above GiB', B,
     "while (v >= 1024.0 && u < 4) {",
     "while (v >= 1024.0 && u < 3) {"),
    #
    # fsils_dev_backend.h: the registry
    #
    ('handles are not checked for their length', B,
     "if (offset > it->second.bytes || bytes > it->second.bytes - offset) {",
     "if (offset > it->second.bytes) {"),
    ('a range may end one byte behind its block', B,
     "bytes > it->second.bytes - offset) {",
     "bytes > it->second.bytes - offset + 1) {"),
    ('the registry counts matrix memory as work memory', B,
     "          m.matrices += it->second.bytes;",
     "          m.work += it->second.bytes;"),
    #
    # fsils_dev_backend.h: structure_error
    #
    ('structure_error accepts 5 unknowns per node', B,
     "  if (dof != 3 && dof != 4) {",
     "  if (dof < 3) {"),
    ('structure_error accepts more owned nodes than nodes', B,
     "  if (nNo < 0 || nnz < 0 || mynNo < 0 || mynNo > nNo) {",
     "  if (nNo < 0 || nnz < 0 || mynNo < 0) {"),
    ('structure_error accepts a row that ends behind the blocks', B,
     "    if (first < 0 || last >= nnz || last < first - 1) {",
     "    if (first < 0 || last > nnz || last < first - 1) {"),
    ('structure_error accepts a row that runs backwards', B,
     "    if (first < 0 || last >= nnz || last < first - 1) {",
     "    if (first < 0 || last >= nnz) {"),
    ('structure_error accepts an empty row before the blocks', B,
     "    if (first < 0 || last >= nnz || last < first - 1) {",
     "    if (last >= nnz || last < first - 1) {"),
    ('structure_error accepts column nNo', B,
     "    if (colPtr[j] < 0 || colPtr[j] >= nNo) {",
     "    if (colPtr[j] < 0 || colPtr[j] > nNo) {"),
    ('structure_error refuses null lists for a matrix without nodes', B,
     "  if ((nNo > 0 && rowPtr == nullptr) || (nnz > 0 && colPtr == nullptr)) {",
     "  if (rowPtr == nullptr || colPtr == nullptr) {"),
    #
    # fsils_dev_backend.h: halo_error
    #
    ('halo_error accepts more halo nodes than buffer positions', B,
     "  if (nPack < 0 || nHalo < 0 || nHalo > nPack || (nPack > 0 && nHalo == 0)) {",
     "  if (nPack < 0 || nHalo < 0 || (nPack > 0 && nHalo == 0)) {"),
    ('halo_error accepts buffer positions without halo nodes', B,
     "  if (nPack < 0 || nHalo < 0 || nHalo > nPack || (nPack > 0 && nHalo == 0)) {",
     "  if (nPack < 0 || nHalo < 0 || nHalo > nPack) {"),
    ('halo_error accepts node nNo in packNode', B,
     "    if (packNode[p] < 0 || packNode[p] >= nNo) {",
     "    if (packNode[p] < 0 || packNode[p] > nNo) {"),
    ('halo_error accepts a negative node in packNode', B,
     "    if (packNode[p] < 0 || packNode[p] >= nNo) {",
     "    if (packNode[p] >= nNo) {"),
    ('halo_error: the positions of the halo nodes need not start at 0', B,
     "  if (haloOff[0] != 0 || haloOff[nHalo] != nPack) {",
     "  if (haloOff[nHalo] != nPack) {"),
    ('halo_error: the positions of the halo nodes need not end at nPack', B,
     "  if (haloOff[0] != 0 || haloOff[nHalo] != nPack) {",
     "  if (haloOff[0] != 0) {"),
    ('halo_error accepts halo node nNo', B,
     "    if (k < 0 || k >= nNo) {",
     "    if (k < 0 || k > nNo) {"),
    ('a halo node may be listed twice', B,
     "    if (nodeSeen[k]) {",
     "    if (false) {"),
    ('halo_error accepts a halo node without positions', B,
     "    if (first < 0 || last > nPack || last <= first) {",
     "    if (first < 0 || last > nPack || last < first) {"),
    ('halo_error accepts a halo node whose positions end behind the buffer', B,
     "    if (first < 0 || last > nPack || last <= first) {",
     "    if (first < 0 || last <= first) {"),
    ('halo_error refuses null lists when nothing is exchanged', B,
     "  if (nPack == 0) {\n    return \"\";\n  }\n  if (packNode == nullptr",
     "  if (packNode == nullptr"),
    ('halo_error accepts a position behind the buffer', B,
     "      if (p < 0 || p >= nPack) {",
     "      if (p < 0 || p > nPack) {"),
    ('halo_error accepts the position of another node', B,
     "      if (packNode[p] != k) {",
     "      if (false) {"),
    ('halo_error accepts positions in descending order', B,
     "      if (q > first && haloPos[q-1] >= p) {",
     "      if (false) {"),
    ('halo_error accepts a position that a node lists twice', B,
     "      if (q > first && haloPos[q-1] >= p) {",
     "      if (q > first && haloPos[q-1] > p) {"),
    #
    # fsils_dev_backend.h: faces_error
    #
    ('faces_error accepts a negative number of faces', B,
     "  if (nFaces < 0) {",
     "  if (false) {"),
    ('faces_error refuses null lists when there are no faces', B,
     "  if (nFaces == 0) {\n    return \"\";\n  }\n  if (ncomp < 1 || ncomp > dof) {",
     "  if (ncomp < 1 || ncomp > dof) {"),
    ('faces_error accepts no components', B,
     "  if (ncomp < 1 || ncomp > dof) {",
     "  if (ncomp > dof) {"),
    ('faces_error accepts more components than unknowns', B,
     "  if (ncomp < 1 || ncomp > dof) {",
     "  if (ncomp < 1) {"),
    ('faces_error: the entries need not start at 0', B,
     "    if (offs[l][0] != 0) {",
     "    if (false) {"),
    ('faces_error accepts lists that end before they start', B,
     "      if (offs[l][f+1] < offs[l][f]) {",
     "      if (false) {"),
    ('faces_error does not look for a null list of values', B,
     "    if (nE > 0 && (nodes[l] == nullptr || vals[l] == nullptr)) {",
     "    if (nE > 0 && nodes[l] == nullptr) {"),
    ('faces_error accepts node nNo', B,
     "      if (nodes[l][e] < 0 || nodes[l][e] >= nNo) {",
     "      if (nodes[l][e] < 0 || nodes[l][e] > nNo) {"),
    ('faces_error accepts negative nodes', B,
     "      if (nodes[l][e] < 0 || nodes[l][e] >= nNo) {",
     "      if (nodes[l][e] >= nNo) {"),
    ('faces_error checks the gather lists only', B,
     "  for (int l = 0; l < 2; l++) {\n    if (offs[l][0] != 0) {",
     "  for (int l = 0; l < 1; l++) {\n    if (offs[l][0] != 0) {"),
    ('two scatter entries may update the same node', B,
     "  if (twice != target.end()) {",
     "  if (false) {"),
    ('faces_error finds a node twice only when its entries follow each other', B,
     "  std::sort(target.begin(), target.end());\n",
     ""),
    #
    # fsils_dev_backend.h: matrices
    #
    ('vector length computed in int', B,
     "A->len = mul_(static_cast<size_t>(dof), static_cast<size_t>(nNo), what);",
     "A->len = static_cast<size_t>(dof * nNo);"),
    ('owned length computed in int', B,
     "A->owned = static_cast<size_t>(dof) * static_cast<size_t>(mynNo);",
     "A->owned = static_cast<size_t>(dof * mynNo);"),
    ('matrix_create sends one entry of rowPtr per node', B,
     "send_(A->rowPtr, rowPtr, 2 * static_cast<size_t>(nNo), what);",
     "send_(A->rowPtr, rowPtr, static_cast<size_t>(nNo), what);"),
    ('matrix_create keeps what it made when the device fails', B,
     "        release_matrix_(A, what, false);\n        throw;",
     "        throw;"),
    ('a destroyed matrix stays in the list of the back end', B,
     "      matrices_.erase(A);\n      const std::unique_ptr<Matrix> gone(A);",
     "      const std::unique_ptr<Matrix> gone(A);"),
    ('matrix_destroy does not report a release that fails', B,
     "release_matrix_(A, what, true);",
     "release_matrix_(A, what, false);"),
    ('matrix_destroy(nullptr) is an error', B,
     "      if (A == nullptr) {\n        return;\n      }\n      mat_(A, what);\n      matrices_.erase(A);",
     "      mat_(A, what);\n      matrices_.erase(A);"),
    ('matrix_destroy leaves the halo buffer on the device', B,
     "DevArray<double>* doubles[] = {&A->val, &A->haloBuf, &A->gVal, &A->sVal, &A->fCS};",
     "DevArray<double>* doubles[] = {&A->val, &A->gVal, &A->sVal, &A->fCS};"),
    ('matrix_destroy leaves the faces of the scatter entries on the device', B,
     "&A->gNode, &A->sNode, &A->sFace};",
     "&A->gNode, &A->sNode};"),
    ('matrix_destroy throws the last failure of a release, not the first', B,
     "          if (first.empty()) {\n            first = e.what();\n          }\n        }\n      }\n      for (DevArray<double>* a : doubles) {",
     "          first = e.what();\n        }\n      }\n      for (DevArray<double>* a : doubles) {"),
    ('matrix_create is accepted after shutdown', B,
     "      const char* what = \"matrix_create\";\n      alive_(what);\n",
     "      const char* what = \"matrix_create\";\n"),
    ('matrix_destroy is accepted after shutdown', B,
     "      const char* what = \"matrix_destroy\";\n      alive_(what);\n",
     "      const char* what = \"matrix_destroy\";\n"),
    ('matrix_set_values refuses null values for a matrix without blocks', B,
     "      if (A->nnz > 0 && Val == nullptr) {",
     "      if (Val == nullptr) {"),
    ('values that failed to be sent count as sent', B,
     "      upload_(A->val.p, Val, static_cast<size_t>(A->dof) * static_cast<size_t>(A->dof) * static_cast<size_t>(A->nnz), what);\n      A->hasValues = true;",
     "      A->hasValues = true;\n      upload_(A->val.p, Val, static_cast<size_t>(A->dof) * static_cast<size_t>(A->dof) * static_cast<size_t>(A->nnz), what);"),
    ('a matrix keeps its values when new ones could not be sent', B,
     "      A->hasValues = false;\n      upload_(A->val.p, Val,",
     "      upload_(A->val.p, Val,"),
    ('matrix_set_halo forgets its lists before it refuses new ones', B,
     "      if (!problem.empty()) {\n        fail_(what, problem);\n      }\n      A->nPack = 0;\n      A->nHalo = 0;\n",
     "      A->nPack = 0;\n      A->nHalo = 0;\n      if (!problem.empty()) {\n        fail_(what, problem);\n      }\n"),
    ('matrix_set_faces forgets its faces before it refuses new ones', B,
     "      if (!problem.empty()) {\n        fail_(what, problem);\n      }\n      A->nFaces = 0;\n",
     "      A->nFaces = 0;\n      if (!problem.empty()) {\n        fail_(what, problem);\n      }\n"),
    ('matrix_set_values takes the values away before it refuses null values', B,
     "      if (A->nnz > 0 && Val == nullptr) {\n        fail_(what, \"Val is null\");\n      }\n      // Values that have not arrived",
     "      A->hasValues = false;\n      if (A->nnz > 0 && Val == nullptr) {\n        fail_(what, \"Val is null\");\n      }\n      // Values that have not arrived"),
    ('matrix_set_values does not send the values', B,
     "      upload_(A->val.p, Val, static_cast<size_t>(A->dof) * static_cast<size_t>(A->dof) * static_cast<size_t>(A->nnz), what);\n",
     ""),
    ('spmv runs on a matrix that has no values yet', B,
     "      if (!A->hasValues) {\n        fail_(what, \"the matrix has no values yet (matrix_set_values)\");\n      }\n",
     ""),
    #
    # fsils_dev_backend.h: halo lists
    #
    ('matrix_set_halo without positions leaves the old lists in use', B,
     "      A->nPack = 0;\n      A->nHalo = 0;\n      if (nPack == 0) {\n        return;\n      }",
     "      if (nPack == 0) {\n        return;\n      }\n      A->nPack = 0;\n      A->nHalo = 0;"),
    ('halo lists that fail to be sent leave the old sizes in use', B,
     "      A->nPack = 0;\n      A->nHalo = 0;\n      if (nPack == 0) {\n        return;\n      }",
     "      if (nPack == 0) {\n        A->nPack = 0;\n        A->nHalo = 0;\n        return;\n      }"),
    ('matrix_set_halo sends haloOff without its last entry', B,
     "send_(A->haloOff, haloOff, static_cast<size_t>(nHalo) + 1, what);",
     "send_(A->haloOff, haloOff, static_cast<size_t>(nHalo), what);"),
    ('the halo buffer is made for one unknown per node', B,
     "reserve_(A->haloBuf, mul_(static_cast<size_t>(A->dof), static_cast<size_t>(nPack), what), MemKind::work, what);",
     "reserve_(A->haloBuf, static_cast<size_t>(nPack), MemKind::work, what);"),
    ('the halo buffer is counted as matrix memory', B,
     "static_cast<size_t>(nPack), what), MemKind::work, what);",
     "static_cast<size_t>(nPack), what), MemKind::matrices, what);"),
    #
    # fsils_dev_backend.h: faces
    #
    ('matrix_set_faces without faces leaves the old faces in use', B,
     "      A->nFaces = 0;\n      A->ncomp = 0;\n      A->nGather = 0;\n      A->nScatter = 0;\n      A->gatherSegLen = 0;\n      if (nFaces == 0) {\n        return;\n      }",
     "      if (nFaces == 0) {\n        return;\n      }"),
    ('face lists that fail to be sent leave the old sizes in use', B,
     "      A->nFaces = 0;\n      A->ncomp = 0;\n      A->nGather = 0;\n      A->nScatter = 0;\n      A->gatherSegLen = 0;\n      if (nFaces == 0) {\n        return;\n      }",
     "      if (nFaces == 0) {\n        A->nFaces = 0;\n        A->ncomp = 0;\n        A->nGather = 0;\n        A->nScatter = 0;\n        A->gatherSegLen = 0;\n        return;\n      }"),
    ('the first scatter entry of every face is given to face 0', B,
     "        for (int e = sOff[f]; e < sOff[f+1]; e++) {\n          face[e] = f;",
     "        for (int e = sOff[f] + 1; e < sOff[f+1]; e++) {\n          face[e] = f;"),
    ('the longest gather list is measured on the scatter lists', B,
     "longest = std::max(longest, static_cast<size_t>(gOff[f+1] - gOff[f]));",
     "longest = std::max(longest, static_cast<size_t>(sOff[f+1] - sOff[f]));"),
    ('the grid of bc_gather is chosen for the gather entries of all faces together', B,
     "      A->gatherSegLen = longest;",
     "      A->gatherSegLen = nG;"),
    ('the face of an entry is not sent', B,
     "      send_(A->sFace, face.data(), nS, what);",
     "      reserve_(A->sFace, nS, MemKind::matrices, what);"),
    ('the scatter values are sent with the size of the gather values', B,
     "send_(A->sVal, sVal, nC * nS, what);",
     "send_(A->sVal, sVal, nC * nG, what);"),
    ('the gather values are sent for one component', B,
     "send_(A->gVal, gVal, nC * nG, what);",
     "send_(A->gVal, gVal, nG, what);"),
    ('the staging buffer of the faces holds one value per face', B,
     "reserve_(A->fCS, 2 * nF, MemKind::work, what);",
     "reserve_(A->fCS, nF, MemKind::work, what);"),
    #
    # fsils_dev_backend.h: vectors
    #
    ('vec_create accepts a request for no vectors', B,
     "      if (count == 0) {\n        fail_(what, \"no vectors were asked for\");\n      }\n",
     ""),
    ('vec_create asks the device for 0 bytes when a vector has no values', B,
     "return alloc_<double>(values > 0 ? values : 1, MemKind::vectors, A->len * sizeof(double), what);",
     "return alloc_<double>(values, MemKind::vectors, A->len * sizeof(double), what);"),
    ('vec_destroy(nullptr) is an error', B,
     "      if (d == nullptr) {\n        return;\n      }\n      std::uintptr_t start = 0;\n      const Registry::Entry* e = reg_.find(d, 0, start);",
     "      std::uintptr_t start = 0;\n      const Registry::Entry* e = reg_.find(d, 0, start);"),
    ('vec_destroy accepts a handle inside a block', B,
     "      if (e == nullptr || e->kind != MemKind::vectors || start != reinterpret_cast<std::uintptr_t>(d)) {",
     "      if (e == nullptr || e->kind != MemKind::vectors) {"),
    ('vec_destroy releases device memory that is not a vector', B,
     "      if (e == nullptr || e->kind != MemKind::vectors || start != reinterpret_cast<std::uintptr_t>(d)) {",
     "      if (e == nullptr || start != reinterpret_cast<std::uintptr_t>(d)) {"),
    ('vec_destroy is accepted after shutdown', B,
     "      const char* what = \"vec_destroy\";\n      alive_(what);\n",
     "      const char* what = \"vec_destroy\";\n"),
    ('vec_zero of a vector without values calls the runtime', B,
     "      if (A->len == 0) {\n        return;\n      }\n      rt_.zero(",
     "      rt_.zero("),
    ('vec_upload refuses a null host array for vectors without values', B,
     "      if (A->len == 0) {\n        return;\n      }\n      if (h == nullptr) {\n        fail_(what, \"the host array is null\");\n      }\n      rt_.upload(",
     "      if (h == nullptr) {\n        fail_(what, \"the host array is null\");\n      }\n      if (A->len == 0) {\n        return;\n      }\n      rt_.upload("),
    ('vec_download refuses a null host array for vectors without values', B,
     "      if (A->len == 0) {\n        return;\n      }\n      if (h == nullptr) {\n        fail_(what, \"the host array is null\");\n      }\n      rt_.download(",
     "      if (h == nullptr) {\n        fail_(what, \"the host array is null\");\n      }\n      if (A->len == 0) {\n        return;\n      }\n      rt_.download("),
    ('vec_zero clears one value too many', B,
     "rt_.zero(x, A->len * sizeof(double), what);",
     "rt_.zero(x, (A->len + 1) * sizeof(double), what);"),
    ('vec_zero is not counted as a launch', B,
     "      rt_.zero(x, A->len * sizeof(double), what);\n      launched_(what);",
     "      rt_.zero(x, A->len * sizeof(double), what);"),
    ('vec_upload is not counted', B,
     "      rt_.upload(x, h, A->len * sizeof(double), what);\n      cnt_.uploads++;",
     "      rt_.upload(x, h, A->len * sizeof(double), what);"),
    ('vec_download copies the owned values only', B,
     "rt_.download(h, x, A->len * sizeof(double), what);",
     "rt_.download(h, x, A->owned * sizeof(double), what);"),
    #
    # fsils_dev_backend.h: vec_, ptr_ and disjoint_
    #
    ('vec_ does not look for a null handle', B,
     "      if (d == nullptr) {\n        fail_(what, std::string(\"vector \") + arg + \" is null\");\n      }\n",
     ""),
    ('vec_ checks the first of several vectors only', B,
     "const size_t bytes = mul_(mul_(count, A->len, what), sizeof(double), what);",
     "const size_t bytes = A->len * sizeof(double);"),
    ('vec_ lets the number of bytes wrap around', B,
     "const size_t bytes = mul_(mul_(count, A->len, what), sizeof(double), what);",
     "const size_t bytes = count * A->len * sizeof(double);"),
    ('vec_ accepts device memory that is not a vector', B,
     "      if (e->kind != MemKind::vectors || e->unit != A->len * sizeof(double)) {",
     "      if (e->unit != A->len * sizeof(double)) {"),
    ('vectors of another length are accepted', B,
     "      if (e->kind != MemKind::vectors || e->unit != A->len * sizeof(double)) {",
     "      if (e->kind != MemKind::vectors) {"),
    ('vec_ accepts a handle inside a vector', B,
     "      if (e->unit == 0 ? offset != 0 : offset % e->unit != 0) {\n        fail_(what, std::string(\"vector \") + arg + \" is not offset by whole vectors\");\n      }\n",
     ""),
    ('vec_ accepts a handle after the handle of vectors without values', B,
     "if (e->unit == 0 ? offset != 0 : offset % e->unit != 0) {",
     "if (e->unit != 0 && offset % e->unit != 0) {"),
    ('vec_ gives the runtime the handle instead of the address', B,
     "      return reinterpret_cast<double*>(e->addr + offset);",
     "      return const_cast<double*>(d);"),
    ('vec_ gives the runtime the first vector of the block', B,
     "      return reinterpret_cast<double*>(e->addr + offset);",
     "      return reinterpret_cast<double*>(e->addr);"),
    ('ptr_ gives the runtime the handle instead of the address', B,
     "      return reinterpret_cast<T*>(e->addr + (reinterpret_cast<std::uintptr_t>(p) - start));",
     "      return p;"),
    ('spmv accepts overlapping x and y', B,
     "      disjoint_(x, A->len, y, A->len, what);\n      const size_t nNo",
     "      const size_t nNo"),
    ('axpy accepts the same vector as x and y', B,
     "      disjoint_(x, A->len, y, A->len, what);\n      launch_(what, A->len, Axpy{a, dx, dy});",
     "      launch_(what, A->len, Axpy{a, dx, dy});"),
    ('copy accepts the same vector as x and y', B,
     "      disjoint_(x, A->len, y, A->len, what);\n      launch_(what, A->len, Copy{dx, dy});",
     "      launch_(what, A->len, Copy{dx, dy});"),
    ('sub_rev accepts the same vector as r and u', B,
     "      disjoint_(r, A->len, u, A->len, what);\n",
     ""),
    ('maxpy accepts an output among its inputs', B,
     "      disjoint_(U, n * A->len, w, A->len, what);\n",
     ""),
    ('maxpy compares its output with its first input only', B,
     "disjoint_(U, n * A->len, w, A->len, what);",
     "disjoint_(U, A->len, w, A->len, what);"),
    ('disjoint_ refuses vectors that only touch', B,
     "      if (x0 < y1 && y0 < x1) {",
     "      if (x0 <= y1 && y0 <= x1) {"),
    ('disjoint_ only refuses the same handle twice', B,
     "      if (x0 < y1 && y0 < x1) {",
     "      if (x0 == y0) {"),
    #
    # fsils_dev_backend.h: operations
    #
    ('spmv uses the 3x3 product for 4 unknowns', B,
     "      if (A->dof == 4) {\n        launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});",
     "      if (A->dof == 5) {\n        launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});"),
    ('spmv with 4 unknowns computes the rows of the owned nodes only', B,
     "launch_(what, nNo, SpmvBsr4{rp, cp, K, dx, dy});",
     "launch_(what, static_cast<size_t>(A->mynNo), SpmvBsr4{rp, cp, K, dx, dy});"),
    ('spmv with 3 unknowns computes the rows of the owned nodes only', B,
     "launch_(what, nNo, SpmvBsr3{rp, cp, K, dx, dy});",
     "launch_(what, static_cast<size_t>(A->mynNo), SpmvBsr3{rp, cp, K, dx, dy});"),
    ('halo_pack without buffer positions asks for a host buffer', B,
     "      const double* dx = vec_(A, x, 1, what, \"x\");\n      if (A->nPack == 0) {\n        return;\n      }\n",
     "      const double* dx = vec_(A, x, 1, what, \"x\");\n"),
    ('bc_gather without faces asks for an array of sums', B,
     "      if (A->nFaces == 0) {\n        return;\n      }\n      if (S_host == nullptr) {",
     "      if (S_host == nullptr) {"),
    ('halo_pack packs one position less', B,
     "launch_(what, A->nPack, HaloPack{idx, dx, buf, dof});",
     "launch_(what, A->nPack - 1, HaloPack{idx, dx, buf, dof});"),
    ('halo_pack copies back one unknown per position', B,
     "download_(buf_host, const_ptr_(A->haloBuf.p, dof * A->nPack, what), dof * A->nPack, what);",
     "download_(buf_host, const_ptr_(A->haloBuf.p, dof * A->nPack, what), A->nPack, what);"),
    ('halo_unpack_add does not send the buffer', B,
     "      upload_(A->haloBuf.p, buf_host, dof * A->nPack, what);\n",
     ""),
    ('halo_unpack_add has a thread per buffer position, not per halo node', B,
     "launch_(what, A->nHalo, HaloUnpackAdd{node, off, pos, buf, dx, dof});",
     "launch_(what, A->nPack, HaloUnpackAdd{node, off, pos, buf, dx, dof});"),
    ('bc_gather: components and unknowns swapped', B,
     "BcGather{off, node, val, dx, A->ncomp, static_cast<size_t>(A->dof)}",
     "BcGather{off, node, val, dx, static_cast<size_t>(A->dof), A->ncomp}"),
    ('bc_scatter: components and unknowns swapped', B,
     "BcScatter{face, node, val, coef, S, dy, A->ncomp, static_cast<size_t>(A->dof)}",
     "BcScatter{face, node, val, coef, S, dy, static_cast<size_t>(A->dof), A->ncomp}"),
    ('bc_scatter does nothing when no face has gather entries', B,
     "      if (A->nFaces == 0 || A->nScatter == 0) {",
     "      if (A->nFaces == 0 || A->nGather == 0) {"),
    ('bc_scatter does not stage the sums of the faces', B,
     "        host_[A->nFaces + f] = S_host[f];\n",
     ""),
    ('bc_scatter stages the sums before the coefficients', B,
     "        host_[f] = coef_host[f];\n        host_[A->nFaces + f] = S_host[f];",
     "        host_[f] = S_host[f];\n        host_[A->nFaces + f] = coef_host[f];"),
    ('bc_scatter sends the coefficients without the sums', B,
     "upload_(A->fCS.p, host_.data(), 2 * A->nFaces, what);",
     "upload_(A->fCS.p, host_.data(), A->nFaces, what);"),
    ('bc_scatter reads the sums where the coefficients are', B,
     "const double* S = coef + A->nFaces;",
     "const double* S = coef;"),
    ('bc_scatter has a thread per face, not per scatter entry', B,
     "launch_(what, A->nScatter, BcScatter{",
     "launch_(what, A->nFaces, BcScatter{"),
    ('dot covers the nodes of other processes too', B,
     "reduce_(what, 1, A->owned, Dot{du, dv, A->owned}, &result);",
     "reduce_(what, 1, A->len, Dot{du, dv, A->len}, &result);"),
    ('dot chooses its grid for the whole vector', B,
     "reduce_(what, 1, A->owned, Dot{du, dv, A->owned}, &result);",
     "reduce_(what, 1, A->len, Dot{du, dv, A->owned}, &result);"),
    ('mdot covers the nodes of other processes too', B,
     "Mdot{dU, dw, A->len, A->owned}",
     "Mdot{dU, dw, A->len, A->len}"),
    ('mdot checks the first vector only', B,
     "const double* dU = vec_(A, U, n, what, \"U\");\n      const double* dw = vec_(A, w, 1, what, \"w\");",
     "const double* dU = vec_(A, U, 1, what, \"U\");\n      const double* dw = vec_(A, w, 1, what, \"w\");"),
    ('mdot does not look for a negative number of vectors', B,
     "      if (count < 0) {\n        fail_(what, \"invalid number of vectors \" + std::to_string(count));\n      }\n      const size_t n = static_cast<size_t>(count);\n      const double* dU = vec_(A, U, n, what, \"U\");\n      const double* dw",
     "      const size_t n = static_cast<size_t>(count);\n      const double* dU = vec_(A, U, n, what, \"U\");\n      const double* dw"),
    ('mdot without vectors asks for an array of results', B,
     "      if (n == 0) {\n        return;\n      }\n      if (out_host == nullptr) {",
     "      if (out_host == nullptr) {"),
    ('maxpy does not look for a negative number of vectors', B,
     "      if (count < 0) {\n        fail_(what, \"invalid number of vectors \" + std::to_string(count));\n      }\n      const size_t n = static_cast<size_t>(count);\n      const double* dU = vec_(A, U, n, what, \"U\");\n      double* dw",
     "      const size_t n = static_cast<size_t>(count);\n      const double* dU = vec_(A, U, n, what, \"U\");\n      double* dw"),
    ('maxpy on vectors without values sends its coefficients', B,
     "      if (n == 0 || A->len == 0) {",
     "      if (n == 0) {"),
    ('axpy runs over the owned values only', B,
     "launch_(what, A->len, Axpy{a, dx, dy});",
     "launch_(what, A->owned, Axpy{a, dx, dy});"),
    ('scal runs over the owned values only', B,
     "launch_(what, A->len, Scal{a, dx});",
     "launch_(what, A->owned, Scal{a, dx});"),
    ('copy runs over the owned values only', B,
     "launch_(what, A->len, Copy{dx, dy});",
     "launch_(what, A->owned, Copy{dx, dy});"),
    ('maxpy passes one vector less', B,
     "launch_(what, A->len, Maxpy{dU, coef, dw, A->len, n});",
     "launch_(what, A->len, Maxpy{dU, coef, dw, A->len, n - 1});"),
    ('maxpy checks the first vector only', B,
     "const double* dU = vec_(A, U, n, what, \"U\");\n      double* dw = vec_(A, w, 1, what, \"w\");",
     "const double* dU = vec_(A, U, 1, what, \"U\");\n      double* dw = vec_(A, w, 1, what, \"w\");"),
    ('maxpy does not send the coefficients', B,
     "      upload_(coef_.p, coef_host, n, what);\n",
     ""),
    #
    # fsils_dev_backend.h: buffers, counters, launches
    #
    ('a buffer that grows is not released', B,
     "        a = DevArray<T>();\n        free_(old, what);\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);",
     "        a = DevArray<T>();\n        (void)old;\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);"),
    ('a buffer that grows is released after the new one is made', B,
     "      if (a.p != nullptr) {\n        const DevArray<T> old = a;\n        a = DevArray<T>();\n        free_(old, what);\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);\n      a.cap = cap;",
     "      const DevArray<T> old = a;\n      a.p = alloc_<T>(cap, kind, 0, what);\n      a.cap = cap;\n      free_(old, what);"),
    ('a buffer whose growth fails is still taken to be there', B,
     "        const DevArray<T> old = a;\n        a = DevArray<T>();\n        free_(old, what);\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);",
     "        const DevArray<T> old = a;\n        free_(old, what);\n      }\n      a.p = alloc_<T>(cap, kind, 0, what);"),
    ('work buffers grow to the size asked for, not to twice their size', B,
     "      if (kind == MemKind::work && a.cap <= SIZE_MAX / 2 && 2 * a.cap > cap) {",
     "      if (false) {"),
    ('the arrays of a matrix grow to twice their size as well', B,
     "      if (kind == MemKind::work && a.cap <= SIZE_MAX / 2 && 2 * a.cap > cap) {",
     "      if (a.cap <= SIZE_MAX / 2 && 2 * a.cap > cap) {"),
    ('a buffer forgets how large it is', B,
     "      a.p = alloc_<T>(cap, kind, 0, what);\n      a.cap = cap;",
     "      a.p = alloc_<T>(cap, kind, 0, what);"),
    ('a copy of no values to the device calls the runtime', B,
     "      if (n == 0) {\n        return;\n      }\n      rt_.upload(ptr_(p, n, what)",
     "      rt_.upload(ptr_(p, n, what)"),
    ('the lists of a matrix are counted as work memory', B,
     "      reserve_(a, n, MemKind::matrices, what);\n      upload_(a.p, host, n, what);",
     "      reserve_(a, n, MemKind::work, what);\n      upload_(a.p, host, n, what);"),
    ('uploads are not counted', B,
     "      rt_.upload(ptr_(p, n, what), host, mul_(n, sizeof(T), what), what);\n      cnt_.uploads++;",
     "      rt_.upload(ptr_(p, n, what), host, mul_(n, sizeof(T), what), what);"),
    ('downloads are not counted', B,
     "      rt_.download(host, dev, mul_(n, sizeof(T), what), what);\n      cnt_.downloads++;",
     "      rt_.download(host, dev, mul_(n, sizeof(T), what), what);"),
    ('launches are not counted', B,
     "      cnt_.launches++;\n",
     ""),
    ('no wait after a launch in the debugging mode', B,
     "      if (opt_.sync) {\n        rt_.sync(what);\n        cnt_.syncs++;\n      }",
     "      if (false) {\n        rt_.sync(what);\n        cnt_.syncs++;\n      }"),
    ('the waits of the debugging mode are not counted', B,
     "        rt_.sync(what);\n        cnt_.syncs++;\n      }\n    }",
     "        rt_.sync(what);\n      }\n    }"),
    ('sync() is not counted', B,
     "      rt_.sync(what);\n      cnt_.syncs++;\n    }\n\n    void shutdown()",
     "      rt_.sync(what);\n    }\n\n    void shutdown()"),
    ('sync() is accepted after shutdown', B,
     "      const char* what = \"sync\";\n      alive_(what);",
     "      const char* what = \"sync\";"),
    ('a range without entries is launched on a grid without blocks', B,
     "      if (n == 0) {\n        return;\n      }\n      const size_t blocks = launch_blocks(n, what, rt_.name());",
     "      const size_t blocks = launch_blocks(n, what, rt_.name());"),
    ('a reduction without terms leaves its results as they are', B,
     "        for (size_t s = 0; s < nSeg; s++) {\n          out[s] = 0.0;\n        }\n        return;",
     "        return;"),
    ('a reduction without terms is launched', B,
     "      if (segLen == 0) {\n        for (size_t s = 0; s < nSeg; s++) {",
     "      if (false) {\n        for (size_t s = 0; s < nSeg; s++) {"),
    ('a reduction without terms does not clear the result of its last segment', B,
     "        for (size_t s = 0; s < nSeg; s++) {\n          out[s] = 0.0;",
     "        for (size_t s = 0; s + 1 < nSeg; s++) {\n          out[s] = 0.0;"),
    ('the buffer of partial sums is made for one block per segment', B,
     "reserve_(partial_, blocks, MemKind::work, what);",
     "reserve_(partial_, nSeg, MemKind::work, what);"),
    ('a reduction copies back one partial sum per segment', B,
     "download_(host_.data(), partial, blocks, what);",
     "download_(host_.data(), partial, nSeg, what);"),
    ('a reduction adds its partial sums as if a segment had one block', B,
     "combine_partials(host_.data(), nSeg, grid.segBlocks, out);",
     "combine_partials(host_.data(), nSeg, 1, out);"),
    ('a reduction uses the grid of a device, whatever its runtime says', B,
     "const ReduceGrid grid = rt_.reduce_grid(segLen);",
     "const ReduceGrid grid = device_reduce_grid(segLen);"),
    #
    # fsils_dev_backend.h: errors, shutdown, destructor
    #
    ('errors do not name the operation', B,
     "return \"[fsils_dev\" + (name.empty() ? name : \" \" + name) + \"] \" + what + \": \";",
     "return \"[fsils_dev\" + (name.empty() ? name : \" \" + name) + \"] \";"),
    ('errors do not name the back end', B,
     "throw std::runtime_error(refusal_head(rt_.name(), what) + text);",
     "throw std::runtime_error(refusal_head(\"\", what) + text);"),
    ('errors name the operation at their end instead of their start', B,
     "throw std::runtime_error(refusal_head(rt_.name(), what) + text);",
     "throw std::runtime_error(\"[fsils_dev \" + std::string(rt_.name()) + \"] \" + text + \" (\" + what + \")\");"),
    ('no error names a back end', B,
     "return \"[fsils_dev\" + (name.empty() ? name : \" \" + name) + \"] \" + what + \": \";",
     "return std::string(\"[fsils_dev] \") + what + \": \";"),
    ('an error without a back end starts with a blank inside the bracket', B,
     "return \"[fsils_dev\" + (name.empty() ? name : \" \" + name) + \"] \" + what + \": \";",
     "return std::string(\"[fsils_dev \") + name + \"] \" + what + \": \";"),
    ('a size that does not fit is refused without the name of the back end', B,
     "      return checked_mul(a, b, what, rt_.name());",
     "      return checked_mul(a, b, what);"),
    ('checked_mul leaves the back end out of its refusal', B,
     "throw std::runtime_error(refusal_head(who, what) + \"the size \"",
     "throw std::runtime_error(refusal_head(\"\", what) + \"the size \""),
    ('launch_blocks leaves the back end out of its refusal', B,
     "throw std::runtime_error(refusal_head(who, what) + \"a launch over \"",
     "throw std::runtime_error(refusal_head(\"\", what) + \"a launch over \""),
    ('reduce_blocks leaves the back end out of its refusal', B,
     "throw std::runtime_error(refusal_head(who, what) + \"a reduction over \"",
     "throw std::runtime_error(refusal_head(\"\", what) + \"a reduction over \""),
    ('reduce_blocks does not hand the name of the back end on to checked_mul', B,
     "const size_t blocks = checked_mul(nSeg, grid.segBlocks, what, who);",
     "const size_t blocks = checked_mul(nSeg, grid.segBlocks, what);"),
    ('a reduction with too many blocks is refused without the name of the back end', B,
     "const size_t blocks = reduce_blocks(nSeg, grid, what, rt_.name());",
     "const size_t blocks = reduce_blocks(nSeg, grid, what);"),
    ('vec_len does not look whether the back end was shut down', B,
     "      const char* what = \"vec_len\";\n      alive_(what);\n",
     "      const char* what = \"vec_len\";\n"),
    ('a second shutdown is an error', B,
     "      if (dead_) {\n        return;\n      }\n      dead_ = true;",
     "      if (dead_) {\n        fail_(what, \"the back end has been shut down\");\n      }\n      dead_ = true;"),
    ('describe reports the matrix memory as work memory', B,
     "format_bytes(m.matrices) + \" matrices, \" + format_bytes(m.work) + \" work\"",
     "format_bytes(m.matrices) + \" matrices, \" + format_bytes(m.matrices) + \" work\""),
    ('shutdown leaves the back end alive', B,
     "      dead_ = true;\n",
     ""),
    ('shutdown forgets its device memory without releasing it', B,
     "      while (reg_.pop(block)) {\n        try {\n          rt_.free(block, what);",
     "      while (reg_.pop(block)) {\n        try {\n          (void)what;"),
    ('shutdown stops at the first release that fails', B,
     "            first = e.what();\n          }\n        }\n      }\n      if (!first.empty()) {\n        throw std::runtime_error(first);\n      }\n    }\n\n    Options opt_;",
     "            first = e.what();\n          }\n          throw;\n        }\n      }\n      if (!first.empty()) {\n        throw std::runtime_error(first);\n      }\n    }\n\n    Options opt_;"),
    ('shutdown does not report a release that fails', B,
     "      if (!first.empty()) {\n        throw std::runtime_error(first);\n      }\n    }\n\n    Options opt_;",
     "    }\n\n    Options opt_;"),
    ('shutdown throws the last failure of a release, not the first', B,
     "          if (first.empty()) {\n            first = e.what();\n          }\n        }\n      }\n      if (!first.empty()) {\n        throw std::runtime_error(first);\n      }\n    }\n\n    Options opt_;",
     "          first = e.what();\n        }\n      }\n      if (!first.empty()) {\n        throw std::runtime_error(first);\n      }\n    }\n\n    Options opt_;"),
    # Not in the list: release_all_ without 'matrices_.clear();'. Every operation
    # asks alive_ before it looks into that set, and release_all_ returns at
    # once when the back end is dead, so the set is never read after a
    # shutdown: the program without the line behaves like the one with it.
    ('the destructor lets the error of a release escape', B,
     "      try {\n        release_all_(\"the end of the back end\");\n      } catch (...) {\n        // A destructor does not throw; shutdown() is there to see errors.\n      }",
     "      release_all_(\"the end of the back end\");"),
    #
    # fsils_dev_host.cpp
    #
    ('host: name() is not "host"', H,
     "      return \"host\";",
     "      return \"cpu\";"),
    ('host: describe() does not tell the order of summation', H,
     "+ (grid_ ? \"a CUDA grid\" : \"FSILS\") +",
     "+ \"FSILS\" +"),
    ('host: every new back end numbers its handles from the first again', H,
     "    explicit HostRuntime(const Options& options) : grid_(options.grid_reduce), reverse_(options.reverse)\n    {\n    }",
     "    explicit HostRuntime(const Options& options) : grid_(options.grid_reduce), reverse_(options.reverse)\n    {\n      next_handle = FIRST_HANDLE;\n    }"),
    ('host: the handles start again when no host back end is left', H,
     "    explicit HostRuntime(const Options& options) : grid_(options.grid_reduce), reverse_(options.reverse)\n    {\n    }",
     "    explicit HostRuntime(const Options& options) : grid_(options.grid_reduce), reverse_(options.reverse)\n    {\n      alive()++;\n    }\n\n"
     "    ~HostRuntime()\n    {\n      if (--alive() == 0) {\n        next_handle = FIRST_HANDLE;\n      }\n    }\n\n"
     "    static int& alive()\n    {\n      static int n = 0;\n      return n;\n    }"),
    ('host: new memory is zero instead of NaN', H,
     "std::memset(block.addr, 0xFF, bytes);",
     "std::memset(block.addr, 0, bytes);"),
    ('host: handles are host addresses', H,
     "block.handle = reinterpret_cast<void*>(next_handle);",
     "block.handle = block.addr;"),
    ('host: handles start inside the address space of a process', H,
     "const std::uintptr_t FIRST_HANDLE = 0x0060000000000000ull;",
     "const std::uintptr_t FIRST_HANDLE = 0x0000600000000000ull;"),
    ('host: blocks are adjacent', H,
     "next_handle += (bytes / HANDLE_PAGE + 2) * HANDLE_PAGE;",
     "next_handle += bytes;"),
    ('host: blocks of whole pages are adjacent', H,
     "next_handle += (bytes / HANDLE_PAGE + 2) * HANDLE_PAGE;",
     "next_handle += ((bytes + HANDLE_PAGE - 1) / HANDLE_PAGE) * HANDLE_PAGE;"),
    ('host: the block after one that ends 8 bytes before a page boundary starts one value later', H,
     "next_handle += (bytes / HANDLE_PAGE + 2) * HANDLE_PAGE;",
     "next_handle += (bytes / HANDLE_PAGE + 1) * HANDLE_PAGE;"),
    ('host: an allocation that fails is not noticed', H,
     "      if (block.addr == nullptr) {",
     "      if (false) {"),
    ('host: large uploads are skipped', H,
     "    void upload(void* dev, const void* host, const size_t bytes, const char*)\n    {\n      std::memcpy(dev, host, bytes);",
     "    void upload(void* dev, const void* host, const size_t bytes, const char*)\n    {\n      if (bytes > 1000000) return;\n      std::memcpy(dev, host, bytes);"),
    ('host: zero leaves the last value', H,
     "std::memset(dev, 0, bytes);",
     "std::memset(dev, 0, bytes - sizeof(double));"),
    ('host: the last thread of every block does not run', H,
     "        for (size_t t = 0; t < BLOCK_THREADS; t++) {\n          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;\n          for_thread",
     "        for (size_t t = 0; t + 1 < BLOCK_THREADS; t++) {\n          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;\n          for_thread"),
    ('host: in descending order block 0 of a launch does not run', H,
     "        const size_t block = reverse_ ? blocks - 1 - b : b;\n        for (size_t t = 0; t < BLOCK_THREADS; t++) {",
     "        const size_t block = reverse_ ? blocks - b : b;\n        for (size_t t = 0; t < BLOCK_THREADS; t++) {"),
    ('host: in descending order thread 0 does not run and thread 256 does', H,
     "          const size_t thread = reverse_ ? BLOCK_THREADS - 1 - t : t;\n          for_thread",
     "          const size_t thread = reverse_ ? BLOCK_THREADS - t : t;\n          for_thread"),
    ('host: reductions always in the order of FSILS', H,
     "return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, 1};",
     "(void)segLen; return ReduceGrid{1, 1};"),
    ('host: reductions always in the order of a grid', H,
     "return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, 1};",
     "return device_reduce_grid(segLen);"),
    ('host: the order of FSILS runs on the 256 threads of a block', H,
     "return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, 1};",
     "return grid_ ? device_reduce_grid(segLen) : ReduceGrid{1, BLOCK_THREADS};"),
    ('host: the tree starts at a quarter of the threads', H,
     "for (size_t width = grid.threads / 2; width > 0; width /= 2) {",
     "for (size_t width = grid.threads / 4; width > 0; width /= 2) {"),
    ('host: the tree stops before its last level', H,
     "for (size_t width = grid.threads / 2; width > 0; width /= 2) {",
     "for (size_t width = grid.threads / 2; width > 1; width /= 2) {"),
    ('host: partial sums stored in launch order, not by block', H,
     "partial[block] = sums[0];",
     "partial[b] = sums[0];"),
    ('host: in descending order block 0 of a reduction does not run', H,
     "        const size_t block = reverse_ ? blocks - 1 - b : b;\n        for (size_t t = 0; t < grid.threads; t++) {\n          const size_t thread = reverse_ ? grid.threads - 1 - t : t;\n          sums[thread]",
     "        const size_t block = reverse_ ? blocks - b : b;\n        for (size_t t = 0; t < grid.threads; t++) {\n          const size_t thread = reverse_ ? grid.threads - 1 - t : t;\n          sums[thread]"),
    ('host: in descending order thread 0 of a reduction adds nothing', H,
     "          const size_t thread = reverse_ ? grid.threads - 1 - t : t;\n          sums[thread] = reduce_thread_sum",
     "          const size_t thread = reverse_ ? grid.threads - t : t;\n          sums[thread] = reduce_thread_sum"),
    ('host: the order of summation and the order of the threads are mixed up', H,
     "grid_(options.grid_reduce), reverse_(options.reverse)",
     "grid_(options.reverse), reverse_(options.grid_reduce)"),
    ('make_host_backend ignores its options', H,
     "  return new BackendImpl<HostRuntime>(options);",
     "  return new BackendImpl<HostRuntime>(Options());"),
    ('make_cuda_backend makes a host back end in a build without CUDA', H,
     "  throw std::runtime_error(\"[fsils_dev cuda] this program was built without the CUDA back end: configure with \"\n      \"-DSV_USE_CUDA=ON to get it, or use the host back end\");",
     "  return make_host_backend(Options());"),
    #
    # What tells a device from the others, the line of the CUDA back end,
    # and what is added to the errors of a first launch and of an
    # allocation that the device refused
    ('cuda_device_identity writes the bus where the device goes', B,
     "static_cast<unsigned>(pciBus) & 0xffu, static_cast<unsigned>(pciDevice) & 0xffu,",
     "static_cast<unsigned>(pciDevice) & 0xffu, static_cast<unsigned>(pciBus) & 0xffu,"),
    ('cuda_device_identity writes the domain with four digits', B,
     "\"%08X:%02X:%02X.0 UUID ",
     "\"%04X:%02X:%02X.0 UUID "),
    ('cuda_device_identity writes the bus with small letters', B,
     "\"%08X:%02X:%02X.0 UUID ",
     "\"%08X:%02x:%02X.0 UUID "),
    ('cuda_device_identity writes the identifier with capital letters', B,
     "UUID %02x%02x%02x%02x-",
     "UUID %02X%02X%02X%02X-"),
    ('cuda_device_identity writes the last byte but one twice', B,
     "uuid[12], uuid[13], uuid[14], uuid[15]);",
     "uuid[12], uuid[13], uuid[14], uuid[14]);"),
    ('cuda_device_identity writes a byte below 16 with one digit', B,
     "-%02x%02x-%02x%02x-%02x%02x-",
     "-%02x%x-%02x%02x-%02x%02x-"),
    ('cuda_device_line leaves out what tells the device from the others', B,
     "+ std::to_string(major) + \".\" + std::to_string(minor) + \", \" + identity + \"), \" + format_bytes(freeBytes)",
     "+ std::to_string(major) + \".\" + std::to_string(minor) + \"), \" + format_bytes(freeBytes)"),
    ('cuda_device_line gives the processes that see the same devices as those of the node', B,
     "+ std::to_string(o.node_size) + \" on the node)\"",
     "+ std::to_string(o.local_size) + \" on the node)\""),
    ('cuda_kernels_context does not name what the kernels were built for', B,
     "the kernels of this program were built for the compute capabilities \" + builtFor",
     "the kernels of this program were built for the compute capabilities \" + std::string()"),
    ('cuda_kernels_context writes the capability of the device the wrong way round', B,
     "\": it is a \" + model + \" of compute capability \" + std::to_string(major) + \".\"\n      + std::to_string(minor)",
     "\": it is a \" + model + \" of compute capability \" + std::to_string(minor) + \".\"\n      + std::to_string(major)"),
    ('cuda_kernels_context does not say which device', B,
     "  return cuda_init_context(id, ndev, o) + \": it is a \"",
     "  return std::string(\"a device\") + \": it is a \""),
    ('cuda_alloc_note gives the total memory as the free memory', B,
     "\"had \" + format_bytes(freeBytes) + \" of \" + format_bytes(totalBytes)",
     "\"had \" + format_bytes(totalBytes) + \" of \" + format_bytes(totalBytes)"),
    ('cuda_alloc_note gives numbers the device did not give', B,
     "      + (known ? \"had \"",
     "      + (true ? \"had \""),
    ('cuda_alloc_note does not say how much was asked', B,
     "  return \" (\" + format_bytes(bytes) + \" were asked of CUDA device \"",
     "  return \" (\" + format_bytes(0) + \" were asked of CUDA device \""),
    ('cuda_alloc_note names the number of devices as the device', B,
     "\" were asked of CUDA device \" + std::to_string(id) + \" of \" + std::to_string(ndev)",
     "\" were asked of CUDA device \" + std::to_string(ndev) + \" of \" + std::to_string(ndev)"),
    ('a back end does not pass on what its runtime gives for its device', B,
     "      return rt_.device();",
     "      return \"\";"),
    ('the host back end claims to have a device', H,
     "    // The host back end has no device.\n    std::string device() const\n    {\n      return \"\";",
     "    // The host back end has no device.\n    std::string device() const\n    {\n      return \"host\";"),
]


def local_includes(directory, name, seen=None):
    """The files of 'directory' that 'name' includes, directly or not."""
    if seen is None:
        seen = set()
    path = os.path.join(directory, name)
    if name in seen or not os.path.isfile(path):
        return seen
    seen.add(name)
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.match(r'\s*#\s*include\s*"([^"]+)"', line)
            if m:
                local_includes(directory, m.group(1), seen)
    return seen


def run(command, cwd, timeout=None):
    """Runs a command line; returns (status, output), status None on a timeout."""
    proc = subprocess.Popen(command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors='replace', start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        out, _ = proc.communicate()
        return None, out


def copy_sources(source, target):
    os.makedirs(target)
    for name in sorted(os.listdir(source)):
        if name.endswith(('.h', '.cpp', '.cu')):
            shutil.copy2(os.path.join(source, name), os.path.join(target, name))


def build(directory, changed, base):
    """Builds the test program in 'directory' from directory/src. Objects that
    do not depend on the file 'changed' are copied from the directory 'base'
    (None: everything is compiled). Returns '' or the output of the compiler."""
    src = os.path.join(directory, 'src')
    with open(os.path.join(directory, 'stub_solver.cpp'), 'w') as f:
        f.write(STUB)
    units = UNITS + [('stub_solver.o', os.path.join('..', 'stub_solver.cpp'), 'mpicxx', FLAGS + ' -Isrc')]
    for obj, source, compiler, flags in units:
        depends = local_includes(src, source) if not source.startswith('..') else local_includes(src, 'fsils_dev_test.h')
        if base is not None and changed not in depends:
            shutil.copy2(os.path.join(base, obj), os.path.join(directory, obj))
            continue
        status, out = run('%s %s -c %s -o %s' % (compiler, flags, os.path.join('src', source), obj), directory)
        if status != 0:
            return out
    status, out = run('mpicxx test.o test_backend.o stub_solver.o host.o -o test_backend', directory)
    return '' if status == 0 else out


def test(directory, launcher, timeout):
    """Runs part 1. Returns (status or None, failed checks, the last line if the
    program reached it)."""
    status, out = run((launcher + ' ' if launcher else '') + './test_backend --only backend', directory, timeout)
    lines = out.split('\n')
    fails = [l for l in lines if l.startswith('FAIL') or l.startswith('ERROR')]
    summary = [l for l in lines if re.match(r'\d+ checks passed, \d+ failed', l)]
    return status, fails, (summary[-1] if summary else '')


def one_defect(index, args, work, base, expected):
    name, filename, old, new = MUTATIONS[index]
    directory = os.path.join(work, 'defect_%03d' % index)
    shutil.rmtree(directory, ignore_errors=True)
    copy_sources(args.source, os.path.join(directory, 'src'))
    path = os.path.join(directory, 'src', filename)
    with open(path, encoding='utf-8') as f:
        text = f.read()
    if text.count(old) != 1:
        return 'MUTATION DID NOT APPLY (the text occurs %d times in %s)' % (text.count(old), filename), ''
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text.replace(old, new))
    problem = build(directory, filename, base)
    if problem:
        first = [l for l in problem.split('\n') if 'error' in l]
        return 'DOES NOT COMPILE', (first[0] if first else problem.strip().split('\n')[0])
    status, fails, summary = test(directory, args.launcher, args.timeout)
    if not args.keep:
        shutil.rmtree(directory, ignore_errors=True)
    if status is None:
        return 'detected: the program does not end within %d s' % args.timeout, ''
    if not summary:
        errors = [l for l in fails if l.startswith('ERROR')]
        return 'detected: the program died (status %d)' % status, (errors[0] if errors else '')
    new_fails = [l for l in fails if l not in expected]
    gone = [l for l in expected if l not in fails]
    if new_fails:
        return 'detected: %d checks fail that pass without the defect' % len(new_fails), new_fails[0]
    if gone:
        return 'detected: %d checks pass that fail without the defect' % len(gone), gone[0]
    return 'NOT DETECTED', ''


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_source = os.path.normpath(os.path.join(here, '..', '..', 'Code', 'Source', 'linear_solver', 'device'))
    parser = argparse.ArgumentParser(description='Mutation run for the device layer of the FSILS device solver.')
    parser.add_argument('source', nargs='?', default=default_source, help='directory of the device layer (default: %(default)s)')
    parser.add_argument('work', nargs='?', default=None, help='scratch directory (default: a new temporary directory)')
    parser.add_argument('--only', type=int, nargs='+', metavar='I', help='run these defects only (numbers as printed)')
    parser.add_argument('--match', metavar='TEXT', help='run only the defects whose description contains TEXT')
    parser.add_argument('--jobs', type=int, default=1, help='defects built and run at the same time (default: 1)')
    parser.add_argument('--timeout', type=int, default=600, help='seconds a run of the test may take (default: 600)')
    parser.add_argument('--launcher', default='mpirun --allow-run-as-root --oversubscribe -np 1',
                        help="what starts the test on one process (default: '%(default)s'; '' runs it directly)")
    parser.add_argument('--keep', action='store_true', help='keep the scratch copy of every defect')
    parser.add_argument('--list', action='store_true', help='only check that every defect applies to the sources')
    args = parser.parse_args()
    args.source = os.path.abspath(args.source)
    chosen = args.only if args.only else list(range(len(MUTATIONS)))
    for i in chosen:
        if i < 0 or i >= len(MUTATIONS):
            parser.error('there is no defect %d (the defects are numbered 0 to %d)' % (i, len(MUTATIONS) - 1))
    if args.match:
        chosen = [i for i in chosen if args.match in MUTATIONS[i][0]]

    if args.list:
        bad = 0
        for i in chosen:
            name, filename, old, new = MUTATIONS[i]
            with open(os.path.join(args.source, filename), encoding='utf-8') as f:
                count = f.read().count(old)
            if count != 1 or old == new:
                bad += 1
            print('[%3d] %s: %s' % (i, name, 'applies' if count == 1 and old != new else 'MUTATION DID NOT APPLY (%d times in %s)'
                                    % (count, filename)))
        print('%d defects, %d do not apply' % (len(chosen), bad))
        return 1 if bad else 0

    made = args.work is None
    work = tempfile.mkdtemp(prefix='fsils_dev_mutate_') if made else os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    try:
        # Without a defect.
        base = os.path.join(work, 'no_defect')
        shutil.rmtree(base, ignore_errors=True)
        copy_sources(args.source, os.path.join(base, 'src'))
        problem = build(base, None, None)
        if problem:
            print('The test program does not build without a defect:\n' + problem)
            return 2
        status, expected, summary = test(base, args.launcher, args.timeout)
        if not summary:
            print('The test program does not reach its end without a defect (status %s).' % status)
            return 2
        print('without a defect: ' + summary)
        for line in expected:
            print('  fails without a defect: ' + line[:300])
        print(flush=True)

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {pool.submit(one_defect, i, args, work, base, expected): i for i in chosen}
            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                verdict, evidence = future.result()
                results[i] = verdict
                print('[%3d] %s: %s%s' % (i, MUTATIONS[i][0], verdict, (' | ' + evidence[:240]) if evidence else ''), flush=True)

        detected = [i for i in chosen if results[i].startswith('detected')]
        missed = [i for i in chosen if results[i] == 'NOT DETECTED']
        broken = [i for i in chosen if i not in detected and i not in missed]
        print()
        print('%d defects, %d detected, %d not detected, %d not run' % (len(chosen), len(detected), len(missed), len(broken)))
        for i in missed + broken:
            print('  [%3d] %s: %s' % (i, MUTATIONS[i][0], results[i]))
        return 0 if len(detected) == len(chosen) else 1
    finally:
        if made and not args.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())

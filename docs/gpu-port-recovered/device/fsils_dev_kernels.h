// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Loop bodies of the FSILS device solver, written once.
//
// Each body is a function object: a plain struct of pointers, integers and
// doubles with operator(). The same text is compiled
//   - by nvcc as device code, run by the two generic kernels of
//     fsils_dev_cuda.cu, and
//   - by the host compiler as inline code, run by the loops of
//     fsils_dev_host.cpp.
//
// Under nvcc the bodies are device-only on purpose: a call to a host
// function is then a compile error. Declared for host and device it would
// only be a warning, which the '-w' of this project hides, and the kernel
// would be compiled to an empty body.
//
// Rules for everything in this file: no std:: calls, no exceptions, no
// static locals, raw arrays only, and every offset into an array computed
// in size_t. Node and block numbers fit into an int, as in FSILS, but
// their products with the number of unknowns do not: a vector may hold
// more than 2^31 values.
//
// Storage is the FSILS layout, see fsils_dev.h:
//   K[dof*dof*j + dof*r + c]   entry (r,c) of block j
//   rp[2*i], rp[2*i+1]         first and last (inclusive) block of row i
//   cp[j]                      block column of block j
//   U[dof*i + r]               unknown r of node i

#ifndef FSILS_DEV_KERNELS_H
#define FSILS_DEV_KERNELS_H

#include <cstddef>

#if defined(__CUDACC__)
  #define FSILS_FN __device__ __forceinline__
#else
  #define FSILS_FN inline
#endif

namespace fsils_dev {

static_assert(sizeof(size_t) == 8, "the device solver needs 64-bit sizes");

// Threads of a block, in element-wise launches and in reductions. A power
// of two: the tree of a reduction halves it down to one.
enum : unsigned { BLOCK_THREADS = 256 };

//------------
// for_thread
//------------
// What one thread of an element-wise launch does: thread 'thread' of block
// 'block' handles entry block*threads + thread, if there is such an entry
// (the last block is rarely full).
//
template <class F>
FSILS_FN void for_thread(const F& f, const size_t n, const size_t block, const size_t threads, const size_t thread)
{
  const size_t t = block * threads + thread;
  if (t < n) {
    f(t);
  }
}

//-------------------
// reduce_thread_sum
//-------------------
// Reduction, first stage. The blocks [s*segBlocks, (s+1)*segBlocks) work on
// segment s. Thread 'thread' of the b-th of them adds the terms
// b*threads + thread, + stride, + 2*stride, ... of that segment, so that
// the threads of a segment visit every term exactly once, whatever the
// length of the segment (the function object knows where it ends).
//
template <class F>
FSILS_FN double reduce_thread_sum(const F& f, const size_t segBlocks, const size_t block, const size_t threads,
    const size_t thread)
{
  const size_t seg = block / segBlocks;
  const size_t first = (block % segBlocks) * threads + thread;
  const size_t stride = segBlocks * threads;
  return f(seg, first, stride);
}

//------------------
// reduce_tree_step
//------------------
// Reduction, second stage: one level of the tree that adds up the sums of
// the threads of a block. The lower 'width' threads each add the sum of the
// thread 'width' places above; width goes threads/2, threads/4, ..., 1 and
// all threads wait for each other between two levels.
//
FSILS_FN void reduce_tree_step(double* sums, const size_t width, const size_t thread)
{
  if (thread < width) {
    sums[thread] = sums[thread] + sums[thread + width];
  }
}

//----------
// SpmvBsr4
//----------
// Row i of KU = K U for 4x4 blocks. The additions are associated as in
// spar_mul::fsils_spar_mul_vv, case 4.
//
struct SpmvBsr4
{
  const int* rp;
  const int* cp;
  const double* K;
  const double* U;
  double* KU;

  FSILS_FN void operator()(const size_t i) const
  {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    const int last = rp[2*i + 1];
    for (int j = rp[2*i]; j <= last; j++) {
      const double* k = K + 16 * static_cast<size_t>(j);
      const double* x = U + 4 * static_cast<size_t>(cp[j]);
      s0 = s0 + k[0]  * x[0] + k[1]  * x[1] + k[2]  * x[2] + k[3]  * x[3];
      s1 = s1 + k[4]  * x[0] + k[5]  * x[1] + k[6]  * x[2] + k[7]  * x[3];
      s2 = s2 + k[8]  * x[0] + k[9]  * x[1] + k[10] * x[2] + k[11] * x[3];
      s3 = s3 + k[12] * x[0] + k[13] * x[1] + k[14] * x[2] + k[15] * x[3];
    }
    double* y = KU + 4 * i;
    y[0] = s0;
    y[1] = s1;
    y[2] = s2;
    y[3] = s3;
  }
};

//----------
// SpmvBsr3
//----------
// Row i of KU = K U for 3x3 blocks (mesh motion); fsils_spar_mul_vv, case 3.
//
struct SpmvBsr3
{
  const int* rp;
  const int* cp;
  const double* K;
  const double* U;
  double* KU;

  FSILS_FN void operator()(const size_t i) const
  {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    const int last = rp[2*i + 1];
    for (int j = rp[2*i]; j <= last; j++) {
      const double* k = K + 9 * static_cast<size_t>(j);
      const double* x = U + 3 * static_cast<size_t>(cp[j]);
      s0 = s0 + k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
      s1 = s1 + k[3] * x[0] + k[4] * x[1] + k[5] * x[2];
      s2 = s2 + k[6] * x[0] + k[7] * x[1] + k[8] * x[2];
    }
    double* y = KU + 3 * i;
    y[0] = s0;
    y[1] = s1;
    y[2] = s2;
  }
};

//------
// Axpy
//------
// y = y + a x (omp_la::omp_sum_v)
//
struct Axpy
{
  double a;
  const double* x;
  double* y;

  FSILS_FN void operator()(const size_t t) const
  {
    y[t] = y[t] + a * x[t];
  }
};

//------
// Scal
//------
// x = a x (omp_la::omp_mul_v)
//
struct Scal
{
  double a;
  double* x;

  FSILS_FN void operator()(const size_t t) const
  {
    x[t] = a * x[t];
  }
};

//-----
// Div
//-----
// x = x / a. gmres_v normalises the first Krylov vector by a division, and
// a multiplication with 1/a would differ in the last bit.
//
struct Div
{
  double a;
  double* x;

  FSILS_FN void operator()(const size_t t) const
  {
    x[t] = x[t] / a;
  }
};

//------
// Copy
//------
// y = x
//
struct Copy
{
  const double* x;
  double* y;

  FSILS_FN void operator()(const size_t t) const
  {
    y[t] = x[t];
  }
};

//--------
// SubRev
//--------
// u = r - u: turns K x, just computed in place, into the residual.
//
struct SubRev
{
  const double* r;
  double* u;

  FSILS_FN void operator()(const size_t t) const
  {
    u[t] = r[t] - u[t];
  }
};

//-------
// Maxpy
//-------
// w = w + sum_j coef[j] U_j, where U_j starts at U + j*len. The terms are
// added to w one by one with j ascending, which is what 'count' successive
// Axpy launches compute.
//
struct Maxpy
{
  const double* U;
  const double* coef;
  double* w;
  size_t len;
  size_t count;

  FSILS_FN void operator()(const size_t t) const
  {
    double s = w[t];
    for (size_t j = 0; j < count; j++) {
      s = s + coef[j] * U[j * len + t];
    }
    w[t] = s;
  }
};

//-----
// Dot
//-----
// One segment: the sum of u[t]*v[t] over t < n. With first = 0 and
// stride = 1 this is dot::fsils_dot_v in its own order.
//
struct Dot
{
  const double* u;
  const double* v;
  size_t n;

  FSILS_FN double operator()(const size_t, const size_t first, const size_t stride) const
  {
    double s = 0.0;
    for (size_t t = first; t < n; t += stride) {
      s = s + u[t] * v[t];
    }
    return s;
  }
};

//------
// Mdot
//------
// Segment j: the sum of U_j[t]*w[t] over t < n, where U_j starts at
// U + j*len. Segment j is Dot of U_j and w, term for term.
//
struct Mdot
{
  const double* U;
  const double* w;
  size_t len;
  size_t n;

  FSILS_FN double operator()(const size_t j, const size_t first, const size_t stride) const
  {
    const double* u = U + j * len;
    double s = 0.0;
    for (size_t t = first; t < n; t += stride) {
      s = s + u[t] * w[t];
    }
    return s;
  }
};

//----------
// BcGather
//----------
// Coupled faces, first half of add_bc_mul: v_f . X. Two segments per face
// (see matrix_set_faces in fsils_dev.h): segment 2f adds over the entries
// [off[f], mid[f]) and leaves out those whose node is not below lim[f];
// segment 2f+1 adds over the entries [mid[f], off[f+1]). Within an entry the
// nsd products are added one by one, as add_bc_mul does.
//
struct BcGather
{
  const int* off;
  const int* mid;
  const int* lim;
  const int* node;
  const double* val;
  const double* X;
  size_t nsd;
  size_t dof;

  FSILS_FN double operator()(const size_t seg, const size_t first, const size_t stride) const
  {
    const size_t f = seg / 2;
    const bool partA = (seg % 2 == 0);
    const size_t begin = partA ? off[f] : mid[f];
    const size_t end = partA ? mid[f] : off[f+1];
    double s = 0.0;
    for (size_t e = begin + first; e < end; e += stride) {
      if (partA && node[e] >= lim[f]) {
        continue;
      }
      const size_t Ac = node[e];
      for (size_t i = 0; i < nsd; i++) {
        s = s + val[nsd * e + i] * X[dof * Ac + i];
      }
    }
    return s;
  }
};

//-----------
// BcScatter
//-----------
// Coupled faces, second half: Y(:, node) += v_f(:, e) * S[f] for entry e.
// Only the first nScat[f] entries of a face are updated (its cap, for one,
// enters the sum only). The back end has checked that no node is updated by
// two entries, so no two threads write the same values.
//
struct BcScatter
{
  const int* off;
  const int* nScat;
  const int* face;
  const int* node;
  const double* val;
  const double* S;
  double* Y;
  size_t nsd;
  size_t dof;

  FSILS_FN void operator()(const size_t e) const
  {
    const size_t f = face[e];
    if (e - off[f] >= static_cast<size_t>(nScat[f])) {
      return;
    }
    const size_t Ac = node[e];
    for (size_t i = 0; i < nsd; i++) {
      Y[dof * Ac + i] = Y[dof * Ac + i] + val[nsd * e + i] * S[f];
    }
  }
};

//----------
// HaloPack
//----------
// buf(:, p) = X(:, idx[p]): the send buffers of fsils_commuv, the requests
// one after the other.
//
struct HaloPack
{
  const int* idx;
  const double* X;
  double* buf;
  size_t dof;

  FSILS_FN void operator()(const size_t p) const
  {
    const size_t k = idx[p];
    for (size_t l = 0; l < dof; l++) {
      buf[dof * p + l] = X[dof * k + l];
    }
  }
};

//---------------
// HaloUnpackAdd
//---------------
// X(:, node[h]) += buf(:, pos[q]) for the positions q in [off[h], off[h+1])
// of halo node h. A node that is shared with several processes has several
// positions; one thread adds them all, in the order fsils_commuv does, so
// that no two threads write the same node and the result has the same bits.
//
struct HaloUnpackAdd
{
  const int* node;
  const int* off;
  const int* pos;
  const double* buf;
  double* X;
  size_t dof;

  FSILS_FN void operator()(const size_t h) const
  {
    const size_t k = node[h];
    const int last = off[h+1];
    for (int q = off[h]; q < last; q++) {
      const size_t p = pos[q];
      for (size_t l = 0; l < dof; l++) {
        X[dof * k + l] = X[dof * k + l] + buf[dof * p + l];
      }
    }
  }
};

};

#endif

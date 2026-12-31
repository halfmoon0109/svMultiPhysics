// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Device interface of the FSILS Krylov solvers.
//
// The solvers of fsils_dev_solver.cpp are written against the abstract class
// Backend and never see where the vectors live. Two back ends implement it,
// both from one source (BackendImpl<RT> in fsils_dev_backend.h):
//
//   make_host_backend()  runs the loops on the CPU (fsils_dev_host.cpp). It
//                        imitates a device on purpose (separate memory,
//                        handles that are not host addresses), so that the
//                        logic of the GPU path can be executed and checked
//                        on a machine without a GPU.
//   make_cuda_backend()  runs the loops on an NVIDIA GPU (fsils_dev_cuda.cu).
//
// This header needs neither CUDA nor MPI nor solver headers, and MPI never
// appears below it: a reduction returns the sum over this process only.
//
// Storage is the FSILS layout, unchanged:
//   Val(dof*dof, nnz)  column-major, each block stored row by row
//   rowPtr(2, nNo)     first and last (inclusive) block of a row; the rows
//                      need not follow each other in storage
//   colPtr(nnz)        block column
//   vectors (dof, nNo) column-major, the mynNo nodes of this process first
//
// Errors are std::runtime_error. The text starts with
// "[fsils_dev <back end>] <operation>: ", the back end and the operation of
// this interface that failed. A back end that cannot be made says instead,
// after "[fsils_dev cuda] ", what is missing.
//
// The three calls that send something for a matrix (matrix_set_values,
// matrix_set_halo, matrix_set_faces) look at what they are given first: a
// call that is refused for its arguments changes nothing, and what the
// matrix held before stays in use. A call that fails later, while it
// reserves memory or sends (memory ran out, the device reported an error),
// leaves the matrix without what was to be replaced: without values, halo
// lists or faces, until they are sent again.
//
// Threads: nothing here is made for more than one. A back end is used by
// one thread at a time, and so are all host back ends of a process together
// (they hand out their handles from one counter); the CUDA back end is used
// by the thread that made it, because the CUDA runtime selects the device
// per thread.

#ifndef FSILS_DEV_H
#define FSILS_DEV_H

#include <cstddef>
#include <string>

namespace fsils_dev {

struct Options
{
  // CUDA device of this process. -1: the processes of a node are spread
  // over its devices in blocks, device = local_rank * devices / local_size.
  int device_id = -1;

  // Rank of this process among the processes of its node that see the same
  // CUDA devices (cuda_visible_devices() gives the same text), and their
  // number. The caller gets them from MPI; this layer does not include MPI.
  // Counted over all processes of the node instead, processes that were
  // each given a part of its devices would leave some of them unused.
  int local_rank = 0;
  int local_size = 1;

  // The number of all processes of the node, whatever they see. It is only
  // said in the line of the back end, next to the two above.
  int node_size = 1;

  // Host back end: add up reductions in the order of the CUDA grid instead
  // of the order of FSILS. The first reproduces the arithmetic of the GPU
  // on a CPU, the second reproduces the CPU solver bit for bit.
  bool grid_reduce = false;

  // Wait for the device after every launch. A fault inside a kernel is then
  // reported at the operation that caused it instead of at a later call.
  bool sync = false;

  // Host back end: run the threads of a launch in descending order. No
  // result may depend on it; a kernel in which two threads write the same
  // entry shows up as a difference.
  bool reverse = false;
};

// Device memory held by a back end, in bytes.
struct MemoryUse
{
  size_t vectors = 0;   // made with vec_create
  size_t matrices = 0;  // structure, values, halo and face lists
  size_t work = 0;      // internal buffers: partial sums, coefficients, halo and face staging
};

// What a back end has done so far.
struct Counters
{
  size_t launches = 0;   // kernels started (element-wise, reductions, fills)
  size_t syncs = 0;      // waits requested by Options::sync or sync()
  size_t uploads = 0;    // host-to-device copies
  size_t downloads = 0;  // device-to-host copies
};

// Structure, values, halo lists and coupled faces of one matrix on the device.
class Matrix;

class Backend
{
  public:
    virtual ~Backend() {}

    // "host" or "cuda"
    virtual const char* name() const = 0;

    // One line for the log: device and memory.
    virtual std::string describe() const = 0;

    // What tells the device of this back end from the other devices of its
    // node; empty for a back end without a device (host).
    virtual std::string device() const = 0;

    virtual MemoryUse memory_use() const = 0;
    virtual Counters counters() const = 0;

    // Wait until the device has finished everything that was launched.
    virtual void sync() = 0;

    // Release all device memory, including matrices and vectors the caller
    // has not destroyed. Every handle is invalid afterwards, and every later
    // operation on matrices or vectors, and sync(), is an error. name(),
    // describe(), memory_use() and counters() still answer, and a further
    // shutdown() does nothing. The destructor does the same without throwing.
    virtual void shutdown() = 0;

    //----------
    // matrices
    //----------

    // Structure of a matrix with dof (3 or 4) unknowns per node; sent once.
    // rowPtr holds 2*nNo and colPtr nnz entries; they are checked here.
    virtual Matrix* matrix_create(int dof, int nNo, int mynNo, int nnz, const int* rowPtr, const int* colPtr) = 0;

    virtual void matrix_destroy(Matrix* A) = 0;

    // Halo lists of fsils_commuv, flattened; sent once.
    //   packNode[p], p < nPack    node whose values go to position p of the
    //                             buffer (requests one after the other)
    //   haloNode[h], h < nHalo    the distinct nodes among packNode
    //   haloPos[q] for q in [haloOff[h], haloOff[h+1])
    //                             the positions that belong to node h,
    //                             ascending: the order in which fsils_commuv
    //                             adds the received values to that node
    virtual void matrix_set_halo(Matrix* A, int nPack, const int* packNode, int nHalo, const int* haloNode,
        const int* haloOff, const int* haloPos) = 0;

    // Values, dof*dof*nnz of them; sent before every solve. If they cannot
    // be sent the matrix has no values, also when it had some before; a
    // null Val for a matrix with blocks is refused and changes nothing.
    virtual void matrix_set_values(Matrix* A, const double* Val) = 0;

    // Coupled faces of add_bc_mul, flattened; sent before every solve
    // because the scaled face vectors change with the preconditioner.
    //
    // A coupled face adds the rank-one operator coef * s g^T to the matrix.
    // Face f has a list of entries for each of its two vectors; an entry is
    // a node with ncomp values (1 <= ncomp <= dof; the unknowns of a node
    // beyond ncomp take no part):
    //   gather   entries [gOff[f], gOff[f+1]) with node gNode[e] and values
    //            gVal[ncomp*e + i]: the vector g. bc_gather() adds g . x
    //            over them. A node may appear more than once.
    //   scatter  entries [sOff[f], sOff[f+1]) with node sNode[e] and values
    //            sVal[ncomp*e + i]: the vector s. bc_scatter() updates these
    //            nodes. No node may be updated by two entries, whether of
    //            one face or of two.
    // A face without entries is allowed. With nFaces = 0 the lists may be
    // null.
    virtual void matrix_set_faces(Matrix* A, int nFaces, int ncomp, const int* gOff, const int* gNode,
        const double* gVal, const int* sOff, const int* sNode, const double* sVal) = 0;

    //---------
    // vectors
    //---------
    // A device vector is a handle of type double*. It is not a host address
    // and must not be dereferenced; it may be offset by whole vectors,
    // d + j*vec_len(A), and handed back to the back end that made it.

    // Values of one vector: dof*nNo.
    virtual size_t vec_len(const Matrix* A) const = 0;

    // 'count' vectors, one after the other. Their contents are undefined
    // (the host back end fills them with NaN).
    virtual double* vec_create(const Matrix* A, size_t count) = 0;

    virtual void vec_destroy(double* d) = 0;

    // One vector each.
    virtual void vec_zero(const Matrix* A, double* d) = 0;
    virtual void vec_upload(const Matrix* A, double* d, const double* h) = 0;
    virtual void vec_download(const Matrix* A, double* h, const double* d) = 0;

    //------------
    // operations
    //------------
    // Arguments named x, y, u, v, w, r, U are device vectors; *_host are
    // host arrays. An output vector must not overlap an input vector.

    // y = K x, rows of this process only (no halo exchange, no faces).
    virtual void spmv(const Matrix* A, const double* x, double* y) = 0;

    // buf(:, p) = x(:, packNode[p]); buf_host receives dof*nPack values.
    virtual void halo_pack(const Matrix* A, const double* x, double* buf_host) = 0;

    // x(:, haloNode[h]) += buf(:, haloPos[q]); buf_host holds dof*nPack values.
    virtual void halo_unpack_add(const Matrix* A, const double* buf_host, double* x) = 0;

    // S_host[f] = sum over the gather entries of face f of
    // gVal(:, e) . x(:, gNode[e]); nFaces values.
    virtual void bc_gather(const Matrix* A, const double* x, double* S_host) = 0;

    // y(:, sNode[e]) += sVal(:, e) * coef_host[f] * S_host[f] for the scatter
    // entries of every face f, the products taken from the left as
    // add_bc_mul takes them. coef_host and S_host hold nFaces values.
    virtual void bc_scatter(const Matrix* A, const double* coef_host, const double* S_host, double* y) = 0;

    // Sum of u*v over the dof*mynNo values of the nodes this process owns.
    virtual double dot(const Matrix* A, const double* u, const double* v) = 0;

    // out_host[j] = dot(U_j, w) for the 'count' vectors that start at U.
    virtual void mdot(const Matrix* A, const double* U, int count, const double* w, double* out_host) = 0;

    // y = y + a x
    virtual void axpy(const Matrix* A, double a, const double* x, double* y) = 0;

    // x = a x
    virtual void scal(const Matrix* A, double a, double* x) = 0;

    // x = x / a
    virtual void div(const Matrix* A, double a, double* x) = 0;

    // y = x
    virtual void copy(const Matrix* A, const double* x, double* y) = 0;

    // u = r - u
    virtual void sub_rev(const Matrix* A, const double* r, double* u) = 0;

    // w = w + sum_j coef_host[j] U_j for the 'count' vectors that start at
    // U. Same result, bit for bit, as 'count' calls of axpy with j ascending
    // (in a build that does not fuse a multiplication and an addition into
    // one instruction; see fsils_dev_host.cpp).
    virtual void maxpy(const Matrix* A, const double* U, int count, const double* coef_host, double* w) = 0;
};

// The caller owns the result (delete it, or call shutdown() first to see
// errors). Both functions exist in every build; without CUDA
// make_cuda_backend() throws.
Backend* make_host_backend(const Options& options);
Backend* make_cuda_backend(const Options& options);

// The CUDA devices this process can see, in the order of their numbers:
// one line each with what Backend::device() gives for it. Two processes of
// a node see the same devices under the same numbers exactly if they get
// the same text. It does not make any device the current one. Exists in
// every build; without CUDA it throws as make_cuda_backend() does.
std::string cuda_visible_devices();

};

#endif

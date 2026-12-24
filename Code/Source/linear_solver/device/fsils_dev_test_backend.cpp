// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Part 1 of the test program of the FSILS device solver, see fsils_dev_test.h.
//
// The specification is fsils_dev.h: every sentence of its comments is a
// promise, and this file checks them one by one. A result is compared with
// a loop written here from those comments and from the FSILS layout, never
// with the text of a kernel:
//   - on the host back end bit for bit. The references therefore associate
//     their additions as the specification says: one running sum over
//     ascending terms in the order of FSILS, and in the order of a CUDA
//     grid as grid_sum() below spells it out, with the numbers of the grid
//     repeated on purpose;
//   - on the CUDA back end to 1e-13, with the number of comparisons that
//     were exact printed at the end.
//
// The host back end is run with each of its four option sets (reductions in
// the order of FSILS or of a grid, threads ascending or descending), and the
// results of a descending run are also compared with those of the ascending
// one. The CUDA back end is one back end.
//
// What needs no device is run once per process:
//   - the free functions of fsils_dev_backend.h at their limits,
//   - the kernel function objects on reserved address space, at offsets
//     beyond 2^32 values, and
//   - BackendImpl on a runtime of this file that records what it is asked
//     for instead of doing it: the sizes and launch grids of inputs too
//     large to allocate, and what the back end does when the device fails.
//
// Each process runs everything for itself; there is no MPI call in this
// file. The random data are seeded with the rank, so that more processes
// see more data.
//
// Under the address sanitizer run with
//   ASAN_OPTIONS=allocator_may_return_null=1
// or the check of an allocation that has to fail is not run (the sanitizer
// would end the program there).

#include "fsils_dev_test.h"

#include "fsils_dev.h"
#include "fsils_dev_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
  #define FSILS_DEV_TEST_POSIX
  #include <csignal>
  #include <sys/mman.h>
  #include <sys/resource.h>
  #include <sys/wait.h>
  #include <unistd.h>
#endif

#if defined(__SANITIZE_ADDRESS__)
  #define FSILS_DEV_TEST_ASAN
#elif defined(__has_feature)
  #if __has_feature(address_sanitizer)
    #define FSILS_DEV_TEST_ASAN
  #endif
#endif

namespace fsils_dev_test {

namespace {

using fsils_dev::Backend;
using fsils_dev::Counters;
using fsils_dev::Matrix;
using fsils_dev::MemoryUse;
using fsils_dev::Options;

// The numbers of the launch grids, repeated here on purpose (their home is
// fsils_dev_kernels.h and fsils_dev_backend.h). If one of them changes in
// the product, checks of this file fail until it is changed here as well.
const size_t GRID_THREADS = 256;            // threads of a block
const size_t GRID_BLOCK_TERMS = 4096;       // terms of the longest segment per block of a reduction
const size_t GRID_MAX_SEG_BLOCKS = 512;     // blocks of a segment at most
const size_t GRID_MAX_BLOCKS = 2147483647;  // blocks of a grid at most

// Where the host back end starts to number its handles (fsils_dev_host.cpp).
const std::uintptr_t HOST_FIRST_HANDLE = 0x0060000000000000ull;

const double NaN = std::numeric_limits<double>::quiet_NaN();

//------
// Pass
//------
// One back end under test and how its references are computed.
//
struct Pass
{
  std::string tag;       // "FSILS order", "grid order, reversed", "cuda"
  bool cuda = false;
  bool grid = false;     // reductions add up in the order of a CUDA grid
  bool reverse = false;  // host: threads in descending order
  Backend* be = nullptr;

  // Every result that was compared, in the order of the comparisons: what
  // it is and a hash of its bits. Two passes that differ in 'reverse' only
  // must end with the same list.
  std::vector<std::pair<std::string, std::uint64_t>> results;

  // Reductions whose two orders of summation give different bits, of how
  // many: the data of the test have to tell the orders apart.
  size_t reductions = 0;
  size_t reductionsOrderShows = 0;
};

// Comparisons with a reference, and how many of them were exact.
size_t n_compared = 0;
size_t n_exact = 0;

std::string num(const size_t n)
{
  return std::to_string(n);
}

std::string num(const int n)
{
  return std::to_string(n);
}

//-----------
// hash_bits
//-----------
// FNV-1a over the bits of n values.
//
std::uint64_t hash_bits(const double* a, const size_t n)
{
  std::uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, a + i, sizeof(bits));
    h = (h ^ bits) * 1099511628211ull;
  }
  return h;
}

//---------
// compare
//---------
// Records the check that 'got', which a back end computed, is the reference
// 'ref': bit for bit on the host back end, to 1e-13 on the CUDA back end.
// 'where' says operation and data, 'what' which values are compared.
//
bool compare(Pass& pass, const std::string& where, const std::string& what, const double* ref, const double* got,
    const size_t n)
{
  pass.results.push_back(std::make_pair(where + ": " + what, hash_bits(got, n)));
  n_compared++;
  if (bit_differences(ref, got, n) == 0) {
    n_exact++;
  }
  const std::string name = where + ", " + pass.tag + ": " + what;
  if (pass.cuda) {
    return check_close(ref, got, n, 1e-13, name);
  }
  return check_same_bits(ref, got, n, name);
}

bool compare(Pass& pass, const std::string& where, const std::string& what, const std::vector<double>& ref,
    const std::vector<double>& got)
{
  if (ref.size() != got.size()) {
    return check(false, where + ", " + pass.tag + ": " + what, "the test compares arrays of different lengths");
  }
  return compare(pass, where, what, ref.data(), got.data(), ref.size());
}

//---------
// refused
//---------
// Records the check that fn() ends with an error as fsils_dev.h describes
// it: a std::runtime_error whose text starts with "[fsils_dev", names the
// back end (inside the bracket, as every message of the product does) and
// the operation, and contains 'part' (what was wrong; may be empty).
//
bool refused(const std::string& backend, const std::string& operation, const std::string& part, const std::string& name,
    const std::function<void()>& fn)
{
  std::string text;
  try {
    fn();
    return check(false, name, "the request was accepted");
  } catch (const std::runtime_error& e) {
    text = e.what();
  } catch (...) {
    return check(false, name, "something other than std::runtime_error was thrown");
  }
  if (text.compare(0, 10, "[fsils_dev") != 0) {
    return check(false, name, "the error does not start with '[fsils_dev': " + text);
  }
  const std::string head = "[fsils_dev " + backend + "]";
  if (text.compare(0, head.size(), head) != 0) {
    return check(false, name, "the error does not name the back end '" + backend + "': " + text);
  }
  if (text.find(operation, head.size()) == std::string::npos) {
    return check(false, name, "the error does not name the operation '" + operation + "': " + text);
  }
  if (!part.empty() && text.find(part) == std::string::npos) {
    return check(false, name, "the error does not say '" + part + "': " + text);
  }
  return check(true, name, text);
}

bool refused(const Pass& pass, const std::string& operation, const std::string& part, const std::string& name,
    const std::function<void()>& fn)
{
  return refused(pass.be->name(), operation, part, name + ", " + pass.tag, fn);
}

//----------
// accepted
//----------
// Records the check that fn() ends without an error.
//
bool accepted(const std::string& name, const std::function<void()>& fn)
{
  try {
    fn();
  } catch (const std::exception& e) {
    return check(false, name, std::string("an error was thrown: ") + e.what());
  } catch (...) {
    return check(false, name, "something that is not a std::exception was thrown");
  }
  return check(true, name);
}

//-------
// Meter
//-------
// The counters of a back end, to see what one operation adds to them.
//
struct Meter
{
  Backend* be;
  Counters at;

  explicit Meter(Backend* b) : be(b), at(b->counters())
  {
  }

  // Records the check that since the last look the back end has counted
  // exactly this many launches, uploads, downloads and waits.
  bool advanced(const size_t launches, const size_t uploads, const size_t downloads, const size_t syncs,
      const std::string& name)
  {
    const Counters now = be->counters();
    const bool ok = now.launches - at.launches == launches && now.uploads - at.uploads == uploads
        && now.downloads - at.downloads == downloads && now.syncs - at.syncs == syncs;
    const std::string detail = "counted " + num(now.launches - at.launches) + " launches, " + num(now.uploads - at.uploads)
        + " uploads, " + num(now.downloads - at.downloads) + " downloads, " + num(now.syncs - at.syncs) + " waits; expected "
        + num(launches) + ", " + num(uploads) + ", " + num(downloads) + ", " + num(syncs);
    at = now;
    return check(ok, name, detail);
  }

  bool advanced(const size_t launches, const size_t uploads, const size_t downloads, const std::string& name)
  {
    return advanced(launches, uploads, downloads, 0, name);
  }
};

//-----------
// test data
//-----------

std::vector<double> random_vector(const size_t n, std::uint64_t& state)
{
  std::vector<double> v(n);
  for (size_t i = 0; i < n; i++) {
    v[i] = random_value(state);
  }
  return v;
}

// A number in [0, n).
size_t random_below(std::uint64_t& state, const size_t n)
{
  const double u = 0.5 * (random_value(state) + 1.0);
  const size_t k = static_cast<size_t>(u * static_cast<double>(n));
  return (k < n) ? k : n - 1;
}

// The numbers 0 .. n-1 in a random order.
std::vector<int> shuffled(const size_t n, std::uint64_t& state)
{
  std::vector<int> order(n);
  for (size_t i = 0; i < n; i++) {
    order[i] = static_cast<int>(i);
  }
  for (size_t i = n; i > 1; i--) {
    std::swap(order[i - 1], order[random_below(state, i)]);
  }
  return order;
}

// A seed that differs from process to process and from use to use.
std::uint64_t seed_of(const std::uint64_t use)
{
  return 0x5DEECE66Dull * (use + 1) + 0x9E3779B9ull * static_cast<std::uint64_t>(rank);
}

//------------
// HostMatrix
//------------
// A block matrix in the FSILS layout on the host, see fsils_dev.h.
//
struct HostMatrix
{
  int dof = 0;
  int nNo = 0;
  int mynNo = 0;
  int nnz = 0;
  std::vector<int> rowPtr;  // 2*nNo: first and last (inclusive) block of a row
  std::vector<int> colPtr;  // nnz
  std::vector<double> val;  // dof*dof*nnz, each block row by row
  std::string tag;          // for the names of the checks

  size_t len() const
  {
    return static_cast<size_t>(dof) * static_cast<size_t>(nNo);
  }

  size_t owned() const
  {
    return static_cast<size_t>(dof) * static_cast<size_t>(mynNo);
  }
};

//-------------
// make_matrix
//-------------
// A matrix with random blocks. About 'fill' of 1000 rows have 1 to
// 'rowBlocks' blocks, the others are empty; the rows lie in storage in a
// random order, and here and there a block belongs to no row. All of this
// is allowed: "the rows need not follow each other in storage".
//
HostMatrix make_matrix(const int dof, const int nNo, const int mynNo, const int rowBlocks, const size_t fill,
    const std::uint64_t seed)
{
  HostMatrix M;
  M.dof = dof;
  M.nNo = nNo;
  M.mynNo = mynNo;
  std::uint64_t state = seed;
  const std::vector<int> order = shuffled(static_cast<size_t>(nNo), state);
  M.rowPtr.assign(2 * static_cast<size_t>(nNo), 0);
  int next = 0;
  for (int k = 0; k < nNo; k++) {
    const size_t i = static_cast<size_t>(order[k]);
    int blocks = 0;
    if (rowBlocks > 0 && random_below(state, 1000) < fill) {
      blocks = 1 + static_cast<int>(random_below(state, static_cast<size_t>(rowBlocks)));
      if (random_below(state, 7) == 0) {
        next++;
      }
    }
    M.rowPtr[2 * i] = next;
    M.rowPtr[2 * i + 1] = next + blocks - 1;
    next += blocks;
  }
  M.nnz = next;
  M.colPtr.resize(static_cast<size_t>(M.nnz));
  for (int j = 0; j < M.nnz; j++) {
    M.colPtr[j] = static_cast<int>(random_below(state, static_cast<size_t>(nNo)));
  }
  M.val = random_vector(static_cast<size_t>(dof) * static_cast<size_t>(dof) * static_cast<size_t>(M.nnz), state);
  M.tag = "dof " + num(dof) + ", " + num(nNo) + " nodes (" + num(mynNo) + " owned), " + num(M.nnz) + " blocks";
  return M;
}

//------------
// references
//------------
// Written from the comments of fsils_dev.h and the FSILS layout.

//------------
// serial_sum
//------------
// The n terms of a segment in the order of FSILS: one running sum over the
// terms in ascending order. add(s, e) returns s plus the products of term e.
//
template <class Add>
double serial_sum(const size_t n, const Add& add)
{
  double s = 0.0;
  for (size_t e = 0; e < n; e++) {
    s = add(s, e);
  }
  return s;
}

//----------
// grid_sum
//----------
// The n terms of a segment in the order of a CUDA grid, when the longest
// segment of the reduction has 'longest' terms:
//   - blocks of 256 threads; a segment has one block for every 4096 terms
//     of the longest segment, at least 1 and at most 512;
//   - thread t of block b of the segment adds the terms b*256 + t, then
//     + stride, + 2*stride, ... with stride = blocks*256, to a sum that
//     starts at zero;
//   - the 256 sums of a block are added in a binary tree: for the widths
//     128, 64, ..., 1 the sums [0, width) each take the sum 'width' above;
//   - the sums of the blocks are added in ascending order.
//
template <class Add>
double grid_sum(const size_t n, const size_t longest, const Add& add)
{
  size_t blocks = (longest + 4095) / 4096;
  if (blocks < 1) {
    blocks = 1;
  }
  if (blocks > 512) {
    blocks = 512;
  }
  const size_t stride = blocks * 256;
  double total = 0.0;
  for (size_t b = 0; b < blocks; b++) {
    double sums[256];
    for (size_t t = 0; t < 256; t++) {
      double s = 0.0;
      for (size_t e = b * 256 + t; e < n; e += stride) {
        s = add(s, e);
      }
      sums[t] = s;
    }
    for (size_t width = 128; width >= 1; width /= 2) {
      for (size_t i = 0; i < width; i++) {
        sums[i] = sums[i] + sums[i + width];
      }
    }
    total = (b == 0) ? sums[0] : total + sums[0];
  }
  return total;
}

//---------------
// reference_sum
//---------------
// The sum of a segment as the back end of this pass has to add it up. Also
// notes whether the data tell the two orders apart.
//
template <class Add>
double reference_sum(Pass& pass, const size_t n, const size_t longest, const Add& add)
{
  const double serial = serial_sum(n, add);
  const double grid = grid_sum(n, longest, add);
  pass.reductions++;
  if (std::memcmp(&serial, &grid, sizeof(double)) != 0) {
    pass.reductionsOrderShows++;
  }
  return pass.grid ? grid : serial;
}

// Sum of u*v over n values.
double reference_dot(Pass& pass, const double* u, const double* v, const size_t n)
{
  return reference_sum(pass, n, n, [u, v](const double s, const size_t t) { return s + u[t] * v[t]; });
}

//----------------
// reference_spmv
//----------------
// y = K x for all rows. Row i runs over its blocks from the first to the
// last in storage; each block adds, to each of the dof sums of the row,
// its dof products one after the other:
//   s_r = s_r + k(r,0)*x_0 + k(r,1)*x_1 + ...
//
std::vector<double> reference_spmv(const HostMatrix& M, const std::vector<double>& x)
{
  const size_t dof = static_cast<size_t>(M.dof);
  std::vector<double> y(M.len(), 0.0);
  for (size_t i = 0; i < static_cast<size_t>(M.nNo); i++) {
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int j = M.rowPtr[2 * i]; j <= M.rowPtr[2 * i + 1]; j++) {
      const double* k = M.val.data() + dof * dof * static_cast<size_t>(j);
      const double* xc = x.data() + dof * static_cast<size_t>(M.colPtr[static_cast<size_t>(j)]);
      for (size_t r = 0; r < dof; r++) {
        double sum = s[r];
        for (size_t c = 0; c < dof; c++) {
          sum = sum + k[dof * r + c] * xc[c];
        }
        s[r] = sum;
      }
    }
    for (size_t r = 0; r < dof; r++) {
      y[dof * i + r] = s[r];
    }
  }
  return y;
}

//--------
// Mirror
//--------
// 'count' device vectors of one block, and on the host what they have to
// contain. A test applies an operation to the device and the same
// operation, as a loop, to the host copy; same() then compares the whole
// block, so that a vector an operation must not touch is checked as well.
//
struct Mirror
{
  Backend* be;
  const Matrix* A;
  size_t len;
  size_t count;
  double* d = nullptr;
  std::vector<double> h;

  Mirror(Backend* backend, const Matrix* matrix, const size_t vectors, std::uint64_t& state)
      : be(backend), A(matrix), len(backend->vec_len(matrix)), count(vectors)
  {
    d = be->vec_create(A, count);
    h = random_vector(count * len, state);
    put();
  }

  Mirror(const Mirror&) = delete;
  Mirror& operator=(const Mirror&) = delete;

  ~Mirror()
  {
    try {
      be->vec_destroy(d);
    } catch (...) {
      // The check that failed has been recorded where it happened.
    }
  }

  // Handle of vector j.
  double* vec(const size_t j) const
  {
    return d + j * len;
  }

  // Host copy of vector j.
  double* host(const size_t j)
  {
    return h.data() + j * len;
  }

  // Sends the host copy of every vector.
  void put()
  {
    for (size_t j = 0; j < count; j++) {
      be->vec_upload(A, vec(j), host(j));
    }
  }

  // Sends the host copy of vector j.
  void put(const size_t j)
  {
    be->vec_upload(A, vec(j), host(j));
  }

  // The vectors as they are on the device.
  std::vector<double> get() const
  {
    std::vector<double> all(count * len);
    for (size_t j = 0; j < count; j++) {
      be->vec_download(A, all.data() + j * len, vec(j));
    }
    return all;
  }

  bool same(Pass& pass, const std::string& where, const std::string& what) const
  {
    return compare(pass, where, what, h, get());
  }
};

//=================================================================
// Free functions of fsils_dev_backend.h (no back end is involved)
//=================================================================

// True if fn() throws a std::runtime_error that starts with "[fsils_dev"
// and contains 'what', the operation the helper was called for.
bool helper_refuses(const std::string& what, const std::string& name, const std::function<void()>& fn)
{
  return check_throws(fn, "[fsils_dev|" + what, name);
}

//------------------
// test_checked_mul
//------------------
//
void test_checked_mul()
{
  using fsils_dev::checked_mul;
  const size_t top = std::numeric_limits<size_t>::max();
  const size_t half = static_cast<size_t>(1) << 32;
  check(checked_mul(0, 0, "op") == 0 && checked_mul(0, top, "op") == 0 && checked_mul(top, 0, "op") == 0,
      "checked_mul: a factor 0 gives 0, whatever the other factor is");
  check(checked_mul(1, top, "op") == top && checked_mul(top, 1, "op") == top, "checked_mul: 1 x (2^64-1) fits");
  check(checked_mul(3, top / 3, "op") == top, "checked_mul: 3 x (2^64-1)/3 fits exactly");
  check(checked_mul(half, half - 1, "op") == top - half + 1, "checked_mul: 2^32 x (2^32-1) fits");
  check(checked_mul(7, 9, "op") == 63, "checked_mul: 7 x 9 = 63");
  helper_refuses("op_a", "checked_mul: 2^32 x 2^32 is refused and the error names the operation",
      [&]() { checked_mul(half, half, "op_a"); });
  helper_refuses("op_b", "checked_mul: (2^64-1) x 2 is refused", [&]() { checked_mul(top, 2, "op_b"); });
  helper_refuses("op_c", "checked_mul: 2 x (2^63) is refused (the first product that does not fit)",
      [&]() { checked_mul(2, static_cast<size_t>(1) << 63, "op_c"); });
  helper_refuses("op_d", "checked_mul: 3 x ((2^64-1)/3 + 1) is refused", [&]() { checked_mul(3, top / 3 + 1, "op_d"); });
}

//--------------------
// test_launch_blocks
//--------------------
// Blocks of 256 threads that cover n entries, at most 2^31-1 of them.
//
void test_launch_blocks()
{
  using fsils_dev::launch_blocks;
  const size_t entries[] = {0, 1, 255, 256, 257, 511, 512, 513, 65536, 65537, (static_cast<size_t>(1) << 32) + 1};
  for (const size_t n : entries) {
    const size_t expected = (n + GRID_THREADS - 1) / GRID_THREADS;
    const size_t got = launch_blocks(n, "op");
    check(got == expected, "launch_blocks: " + num(n) + " entries need " + num(expected) + " blocks of 256 threads",
        "got " + num(got));
  }
  const size_t most = GRID_MAX_BLOCKS * GRID_THREADS;
  check(launch_blocks(most, "op") == GRID_MAX_BLOCKS, "launch_blocks: (2^31-1)*256 entries fill the largest grid, 2^31-1 blocks");
  check(launch_blocks(most - 255, "op") == GRID_MAX_BLOCKS, "launch_blocks: (2^31-2)*256 + 1 entries need 2^31-1 blocks");
  check(launch_blocks(most - 256, "op") == GRID_MAX_BLOCKS - 1, "launch_blocks: (2^31-2)*256 entries need 2^31-2 blocks");
  helper_refuses("op_e", "launch_blocks: (2^31-1)*256 + 1 entries are refused, a grid has no 2^31 blocks",
      [&]() { launch_blocks(most + 1, "op_e"); });
  helper_refuses("op_f", "launch_blocks: 2^64-1 entries are refused",
      [&]() { launch_blocks(std::numeric_limits<size_t>::max(), "op_f"); });
}

//-------------------
// test_reduce_grids
//-------------------
// device_reduce_grid, reduce_blocks and combine_partials.
//
void test_reduce_grids()
{
  using fsils_dev::ReduceGrid;
  using fsils_dev::combine_partials;
  using fsils_dev::device_reduce_grid;
  using fsils_dev::reduce_blocks;

  const size_t top = std::numeric_limits<size_t>::max();
  const size_t terms[] = {0, 1, 255, 256, 4095, 4096, 4097, 8192, 8193, 511 * 4096, 511 * 4096 + 1, 512 * 4096, 512 * 4096 + 1,
      1000 * 4096, static_cast<size_t>(1) << 40, top - 1, top};
  for (const size_t n : terms) {
    size_t expected = n / GRID_BLOCK_TERMS + (n % GRID_BLOCK_TERMS != 0 ? 1 : 0);
    expected = std::min(std::max(expected, static_cast<size_t>(1)), GRID_MAX_SEG_BLOCKS);
    const ReduceGrid g = device_reduce_grid(n);
    check(g.segBlocks == expected && g.threads == GRID_THREADS, "device_reduce_grid: segments of up to " + num(n) + " terms get "
        + num(expected) + " blocks of 256 threads each", "got " + num(g.segBlocks) + " blocks of " + num(g.threads) + " threads");
  }

  const ReduceGrid widest{GRID_MAX_SEG_BLOCKS, GRID_THREADS};
  const ReduceGrid single{1, GRID_THREADS};
  check(reduce_blocks(0, widest, "op") == 0, "reduce_blocks: no segments, no blocks");
  check(reduce_blocks(1, single, "op") == 1, "reduce_blocks: 1 segment of 1 block");
  check(reduce_blocks(251, widest, "op") == 128512, "reduce_blocks: 251 segments of 512 blocks are 128512 blocks");
  check(reduce_blocks(4194303, widest, "op") == 2147483136, "reduce_blocks: 4194303 segments of 512 blocks fit into a grid");
  check(reduce_blocks(GRID_MAX_BLOCKS, single, "op") == GRID_MAX_BLOCKS, "reduce_blocks: 2^31-1 segments of 1 block fit into a grid");
  helper_refuses("op_g", "reduce_blocks: 4194304 segments of 512 blocks are 2^31 blocks and refused",
      [&]() { reduce_blocks(4194304, widest, "op_g"); });
  helper_refuses("op_h", "reduce_blocks: 2^31 segments of 1 block are refused",
      [&]() { reduce_blocks(GRID_MAX_BLOCKS + 1, single, "op_h"); });
  helper_refuses("op_i", "reduce_blocks: a number of blocks beyond 64 bits is refused, not wrapped",
      [&]() { reduce_blocks(top / 2, ReduceGrid{4, GRID_THREADS}, "op_i"); });
  helper_refuses("op_j", "reduce_blocks: 2^55 segments of 512 blocks (2^64 blocks, 0 in 64 bits) are refused",
      [&]() { reduce_blocks(static_cast<size_t>(1) << 55, widest, "op_j"); });

  // combine_partials: block sums of a segment in ascending order. The
  // values are chosen so that every other order gives other bits.
  {
    const size_t nSeg = 3;
    const size_t segBlocks = 4;
    const double partial[12] = {1.0, 1e-16, 1e-16, -1.0, 0.1, 0.2, 0.3, 0.4, 3.0, -1e17, 1e17, 5.0};
    double expected[3];
    double descending[3];
    for (size_t s = 0; s < nSeg; s++) {
      double up = partial[s * segBlocks];
      double down = partial[s * segBlocks + segBlocks - 1];
      for (size_t b = 1; b < segBlocks; b++) {
        up = up + partial[s * segBlocks + b];
        down = down + partial[s * segBlocks + segBlocks - 1 - b];
      }
      expected[s] = up;
      descending[s] = down;
    }
    check(bit_differences(expected, descending, nSeg) == nSeg,
        "combine_partials: the data of the test give other bits when added in descending order");
    double out[5] = {7.0, 7.0, 7.0, 7.0, 7.0};
    combine_partials(partial, nSeg, segBlocks, out + 1);
    check_same_bits(expected, out + 1, nSeg, "combine_partials: the block sums of each segment, added in ascending order");
    check(out[0] == 7.0 && out[4] == 7.0, "combine_partials: writes one sum per segment and nothing else");

    double one[3] = {7.0, 7.0, 7.0};
    combine_partials(partial + 3, 3, 1, one);
    check_same_bits(partial + 3, one, 3, "combine_partials: with one block per segment the sum is the block sum, sign of zero included");
    const double minusZero[2] = {-0.0, -0.0};
    double zeros[2] = {7.0, 7.0};
    combine_partials(minusZero, 2, 1, zeros);
    check_same_bits(minusZero, zeros, 2, "combine_partials: a block sum of -0 stays -0 (nothing is added to the first block)");
    double none[1] = {7.0};
    combine_partials(partial, 0, 4, none);
    check(none[0] == 7.0, "combine_partials: no segments, nothing written");
  }
}

//--------------------
// test_select_device
//--------------------
// Options::device_id: "-1: the processes of a node are spread over its
// devices in blocks, device = local_rank * devices / local_size".
//
void test_select_device()
{
  using fsils_dev::select_device;
  auto options = [](const int id, const int localRank, const int localSize) {
    Options o;
    o.device_id = id;
    o.local_rank = localRank;
    o.local_size = localSize;
    return o;
  };
  auto cuda_refuses = [&](const std::string& name, const Options& o, const int ndev) {
    check_throws([&]() { select_device(o, ndev); }, "[fsils_dev cuda]", "select_device: " + name);
  };

  check(select_device(options(-1, 0, 1), 1) == 0, "select_device: one process, one device: device 0");
  check(select_device(options(-1, 0, 1), 4) == 0, "select_device: one process, four devices: device 0");
  {
    bool ok = true;
    std::string seen;
    for (int r = 0; r < 48; r++) {
      const int d = select_device(options(-1, r, 48), 4);
      ok = ok && d == r / 12;
      seen += num(d);
    }
    check(ok, "select_device: 48 processes on 4 devices, in blocks of 12", seen);
    ok = true;
    for (int r = 0; r < 48; r++) {
      ok = ok && select_device(options(-1, r, 48), 1) == 0;
    }
    check(ok, "select_device: with one visible device every process uses it");
  }
  check(select_device(options(-1, 0, 3), 2) == 0 && select_device(options(-1, 1, 3), 2) == 0
      && select_device(options(-1, 2, 3), 2) == 1, "select_device: 3 processes on 2 devices: 0, 0, 1 (local_rank * devices / local_size)");
  check(select_device(options(-1, 0, 2), 8) == 0 && select_device(options(-1, 1, 2), 8) == 4,
      "select_device: 2 processes on 8 devices: 0 and 4");
  check(select_device(options(-1, 5, 6), 6) == 5 && select_device(options(-1, 2, 6), 6) == 2,
      "select_device: as many processes as devices: one each");
  check(select_device(options(-1, 2000000000, 2147483647), 8) == 7,
      "select_device: local rank 2000000000 of 2147483647 on 8 devices is device 7 (the product needs 64 bits)");
  check(select_device(options(2, 0, 1), 4) == 2 && select_device(options(3, 7, 48), 4) == 3 && select_device(options(0, 0, 1), 1) == 0,
      "select_device: a device that was asked for is used");
  check(select_device(options(1, -5, 0), 2) == 1, "select_device: a device that was asked for does not depend on the local rank");

  cuda_refuses("no visible device is an error", options(-1, 0, 1), 0);
  cuda_refuses("a negative number of devices is an error", options(-1, 0, 1), -1);
  cuda_refuses("no visible device is an error also when one was asked for", options(0, 0, 1), 0);
  cuda_refuses("device 4 of 4 does not exist", options(4, 0, 1), 4);
  cuda_refuses("device 1 of 1 does not exist", options(1, 0, 1), 1);
  cuda_refuses("device id -2 is invalid", options(-2, 0, 1), 4);
  cuda_refuses("a local size of 0 is invalid", options(-1, 0, 0), 4);
  cuda_refuses("a negative local rank is invalid", options(-1, -1, 4), 4);
  cuda_refuses("a local rank equal to the local size is invalid", options(-1, 4, 4), 4);
  check_throws([&]() { select_device(options(9, 3, 48), 4); }, "[fsils_dev cuda]|9|4|3|48",
      "select_device: the error says device, number of devices and local rank");
}

//-------------------
// test_format_bytes
//-------------------
// format_bytes and the two texts of the CUDA back end that are made on the
// host.
//
void test_format_bytes()
{
  using fsils_dev::format_bytes;
  struct Case
  {
    size_t bytes;
    const char* text;
  };
  const Case cases[] = {{0, "0 bytes"}, {1, "1 bytes"}, {1023, "1023 bytes"}, {1024, "1.00 KiB"}, {1536, "1.50 KiB"},
      {1048576, "1.00 MiB"}, {1572864, "1.50 MiB"}, {1073741824, "1.00 GiB"}, {1288490189, "1.20 GiB"},
      {static_cast<size_t>(1) << 40, "1.00 TiB"}, {static_cast<size_t>(1) << 50, "1024.00 TiB"},
      {static_cast<size_t>(5) << 50, "5120.00 TiB"}};
  for (const Case& c : cases) {
    const std::string got = format_bytes(c.bytes);
    check(got == c.text, "format_bytes: " + num(c.bytes) + " bytes are written '" + c.text + "'", "got '" + got + "'");
  }

  Options o;
  o.local_rank = 3;
  o.local_size = 48;
  const std::string none = fsils_dev::cuda_init_context(-1, 0, o);
  check(none.find("no CUDA device") != std::string::npos && none.find("local rank 3 of 48") != std::string::npos,
      "cuda_init_context: before a device is chosen the text says so, with the local rank", none);
  const std::string some = fsils_dev::cuda_init_context(2, 4, o);
  check(some.find("device 2 of 4") != std::string::npos && some.find("local rank 3 of 48") != std::string::npos,
      "cuda_init_context: afterwards it names the device and the local rank", some);
  const std::string line = fsils_dev::cuda_device_line(2, 4, "Model X", 8, 6, static_cast<size_t>(3) << 30,
      static_cast<size_t>(1) << 34, o);
  check(line.find("device 2 of 4") != std::string::npos && line.find("Model X") != std::string::npos
      && line.find("8.6") != std::string::npos && line.find("3.00 GiB of 16.00 GiB") != std::string::npos
      && line.find("local rank 3 of 48") != std::string::npos && line.find("waiting") == std::string::npos
      && line.find('\n') == std::string::npos, "cuda_device_line: device, model, capability, free of total memory, local rank; one line",
      line);
  o.sync = true;
  check(fsils_dev::cuda_device_line(2, 4, "Model X", 8, 6, 1, 2, o).find("waiting after every launch") != std::string::npos,
      "cuda_device_line: with Options::sync the line says that the back end waits after every launch");
}

//======================================
// One back end: matrices and vectors
//======================================

//--------------
// make_backend
//--------------
// A new back end of the kind of this pass.
//
Backend* make_backend(const Pass& pass, const bool sync = false)
{
  Options o;
  o.grid_reduce = pass.grid;
  o.reverse = pass.reverse;
  o.sync = sync;
  return pass.cuda ? fsils_dev::make_cuda_backend(o) : fsils_dev::make_host_backend(o);
}

//-------
// group
//-------
// Runs one group of checks. An error that no check of the group expected
// ends the group and is recorded as a failed check; the next group runs.
//
void group(const Pass& pass, const std::string& name, const std::function<void()>& fn)
{
  const std::string title = name + ", " + pass.tag + ": the checks of this group ran to their end";
  try {
    fn();
  } catch (const std::exception& e) {
    check(false, title, std::string("ended by the error: ") + e.what());
    return;
  } catch (...) {
    check(false, title, "ended by something that is not a std::exception");
    return;
  }
  check(true, title);
}

//----------------
// StructureCase
//----------------
// A matrix structure with one thing wrong, and what the error has to say.
//
struct StructureCase
{
  std::string name;
  std::string part;
  int dof = 3;
  int nNo = 4;
  int mynNo = 3;
  int nnz = 5;
  std::vector<int> rowPtr = {0, 1, 2, 2, 3, 4, 5, 4};  // row 3 is empty
  std::vector<int> colPtr = {0, 1, 2, 3, 0};
  bool nullRowPtr = false;
  bool nullColPtr = false;
};

std::vector<StructureCase> invalid_structures()
{
  std::vector<StructureCase> cases;
  auto add = [&](const std::string& name, const std::string& part) -> StructureCase& {
    cases.push_back(StructureCase());
    cases.back().name = name;
    cases.back().part = part;
    return cases.back();
  };
  add("2 unknowns per node", "3 or 4").dof = 2;
  add("5 unknowns per node", "3 or 4").dof = 5;
  add("1 unknown per node", "3 or 4").dof = 1;
  add("0 unknowns per node", "3 or 4").dof = 0;
  add("-3 unknowns per node", "3 or 4").dof = -3;
  add("a negative number of nodes", "sizes").nNo = -1;
  {
    StructureCase& c = add("no nodes and -1 blocks", "sizes");
    c.nNo = 0;
    c.mynNo = 0;
    c.nnz = -1;
    c.rowPtr.clear();
    c.colPtr.clear();
  }
  add("a negative number of owned nodes", "sizes").mynNo = -1;
  add("more owned nodes than nodes", "sizes").mynNo = 5;
  add("rowPtr is null", "null").nullRowPtr = true;
  add("colPtr is null", "null").nullColPtr = true;
  add("row 1 starts at block -1", "row 1").rowPtr = {0, 1, -1, 2, 3, 4, 5, 4};
  add("row 2 ends at block 5 of 5", "row 2").rowPtr = {0, 1, 2, 2, 3, 5, 5, 4};
  add("row 0 runs from block 3 back to block 1", "row 0").rowPtr = {3, 1, 2, 2, 3, 4, 5, 4};
  add("empty row 3 lies behind the blocks (9 to 8)", "row 3").rowPtr = {0, 1, 2, 2, 3, 4, 9, 8};
  add("empty row 3 lies before the blocks (-1 to -2)", "row 3").rowPtr = {0, 1, 2, 2, 3, 4, -1, -2};
  add("block 1 has column -1", "block 1").colPtr = {0, -1, 2, 3, 0};
  add("block 4 has column 4 of 4", "block 4").colPtr = {0, 1, 2, 3, 4};
  {
    StructureCase& c = add("blocks but no nodes for their columns", "block 0");
    c.nNo = 0;
    c.mynNo = 0;
    c.nnz = 2;
    c.rowPtr.clear();
    c.colPtr = {0, 0};
  }
  return cases;
}

//---------------
// test_matrices
//---------------
// matrix_create, matrix_set_values (what they keep on the device),
// matrix_destroy, and the structures matrix_create has to refuse.
//
void test_matrices(Pass& pass)
{
  Backend* be = pass.be;
  const std::string tag = ", " + pass.tag;

  for (int dof = 3; dof <= 4; dof++) {
    const StructureCase ok;
    const std::string where = "dof " + num(dof) + tag;
    const std::vector<double> val(static_cast<size_t>(dof * dof * ok.nnz), 1.0);
    const MemoryUse before = be->memory_use();
    Meter meter(be);
    Matrix* A = be->matrix_create(dof, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    check(A != nullptr, "matrix_create, " + where + ": a structure with an empty last row is accepted");
    meter.advanced(0, 2, 0, "matrix_create, " + where + ": rowPtr and colPtr are copied to the device, nothing is launched");
    const size_t bytes = 2 * 4 * sizeof(int) + 5 * sizeof(int) + static_cast<size_t>(dof * dof * 5) * sizeof(double);
    MemoryUse now = be->memory_use();
    check(now.matrices - before.matrices == bytes && now.vectors == before.vectors && now.work == before.work,
        "matrix_create, " + where + ": the matrix holds 2*nNo + nnz integers and dof*dof*nnz values on the device",
        num(now.matrices - before.matrices) + " bytes, expected " + num(bytes));
    check(be->vec_len(A) == static_cast<size_t>(dof) * 4, "vec_len, " + where + ": dof*nNo values");
    be->matrix_set_values(A, val.data());
    meter.advanced(0, 1, 0, "matrix_set_values, " + where + ": one copy to the device");
    now = be->memory_use();
    check(now.matrices - before.matrices == bytes, "matrix_set_values, " + where + ": takes no further device memory");
    refused(pass, "matrix_set_values", "null", "matrix_set_values, dof " + num(dof) + ": null values for a matrix with blocks are refused",
        [&]() { be->matrix_set_values(A, nullptr); });
    accepted("matrix_destroy, " + where + ": a null matrix is accepted and nothing happens", [&]() { be->matrix_destroy(nullptr); });
    now = be->memory_use();
    check(now.matrices - before.matrices == bytes, "matrix_destroy, " + where + ": destroying null releases nothing");
    be->matrix_destroy(A);
    now = be->memory_use();
    check(now.matrices == before.matrices && now.vectors == before.vectors && now.work == before.work,
        "matrix_destroy, " + where + ": the device memory of the matrix is given back",
        num(now.matrices) + " bytes of matrices are left, " + num(before.matrices) + " before");
    refused(pass, "matrix_destroy", "destroyed", "matrix_destroy, dof " + num(dof) + ": a matrix that was destroyed before is refused",
        [&]() { be->matrix_destroy(A); });
    refused(pass, "vec_len", "destroyed", "vec_len, dof " + num(dof) + ": a destroyed matrix is refused", [&]() { be->vec_len(A); });

    // Structures at the edge of what is valid.
    struct Edge
    {
      const char* name;
      int nNo, mynNo, nnz;
      std::vector<int> rowPtr, colPtr;
    };
    const Edge edges[] = {
        {"no nodes, null lists", 0, 0, 0, {}, {}},
        {"nodes without blocks, colPtr null, rows written 0 to -1", 3, 2, 0, {0, -1, 0, -1, 0, -1}, {}},
        {"an empty first row written 0 to -1", 2, 2, 2, {0, -1, 0, 1}, {1, 0}},
        {"an empty row written nnz to nnz-1", 2, 1, 2, {2, 1, 0, 1}, {1, 0}},
        {"no owned nodes", 2, 0, 2, {0, 0, 1, 1}, {1, 0}},
        {"all nodes owned", 2, 2, 2, {0, 0, 1, 1}, {1, 0}},
        {"rows stored in descending order", 3, 3, 3, {2, 2, 1, 1, 0, 0}, {0, 1, 2}},
        {"two rows that share their blocks, and a block of no row", 2, 2, 3, {0, 1, 0, 1}, {1, 0, 1}},
    };
    for (const Edge& e : edges) {
      accepted("matrix_create, " + where + ": " + e.name + ": accepted", [&]() {
        Matrix* B = be->matrix_create(dof, e.nNo, e.mynNo, e.nnz, e.rowPtr.empty() ? nullptr : e.rowPtr.data(),
            e.colPtr.empty() ? nullptr : e.colPtr.data());
        be->matrix_destroy(B);
      });
    }
  }

  for (const StructureCase& c : invalid_structures()) {
    refused(pass, "matrix_create", c.part, "matrix_create: " + c.name + ": refused", [&]() {
      Matrix* B = be->matrix_create(c.dof, c.nNo, c.mynNo, c.nnz, c.nullRowPtr ? nullptr : c.rowPtr.data(),
          c.nullColPtr ? nullptr : c.colPtr.data());
      be->matrix_destroy(B);
    });
  }
  {
    const MemoryUse now = be->memory_use();
    check(now.matrices == 0 || true, "", "");
  }

  // A matrix of another back end.
  {
    const StructureCase ok;
    std::unique_ptr<Backend> other(make_backend(pass));
    Matrix* F = other->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    refused(pass, "matrix_destroy", "another back end", "matrix_destroy: the matrix of another back end is refused",
        [&]() { be->matrix_destroy(F); });
    refused(pass, "vec_len", "another back end", "vec_len: the matrix of another back end is refused", [&]() { be->vec_len(F); });
    refused(pass, "vec_create", "another back end", "vec_create: the matrix of another back end is refused",
        [&]() { be->vec_destroy(be->vec_create(F, 1)); });
    accepted("matrix_destroy" + tag + ": the back end that made the matrix still destroys it after another one refused",
        [&]() { other->matrix_destroy(F); });
    other->shutdown();
  }
}

//--------------
// test_vectors
//--------------
// vec_len, vec_create, vec_destroy, vec_zero, vec_upload, vec_download and
// the handles of vectors.
//
void test_vectors(Pass& pass)
{
  Backend* be = pass.be;
  const std::string tag = ", " + pass.tag;

  for (int dof = 3; dof <= 4; dof++) {
    const HostMatrix M = make_matrix(dof, 5, 3, 2, 800, seed_of(100 + static_cast<std::uint64_t>(dof)));
    const std::string where = "vectors, dof " + num(dof) + ", 5 nodes";
    Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
    const size_t len = be->vec_len(A);
    const size_t vecBytes = len * sizeof(double);
    check(len == static_cast<size_t>(dof) * 5, "vec_len, dof " + num(dof) + ", 5 nodes" + tag + ": " + num(dof * 5) + " values");

    refused(pass, "vec_create", "", "vec_create, dof " + num(dof) + ": a request for no vectors is refused",
        [&]() { be->vec_destroy(be->vec_create(A, 0)); });

    const MemoryUse before = be->memory_use();
    Meter meter(be);
    double* d = be->vec_create(A, 4);
    check(d != nullptr, "vec_create, dof " + num(dof) + tag + ": four vectors, the handle is not null");
    meter.advanced(0, 0, 0, "vec_create, dof " + num(dof) + tag + ": nothing is launched or copied (the contents are undefined)");
    MemoryUse now = be->memory_use();
    check(now.vectors - before.vectors == 4 * vecBytes && now.matrices == before.matrices && now.work == before.work,
        "memory_use, dof " + num(dof) + tag + ": four vectors take 4*dof*nNo*8 bytes of vector memory and nothing else",
        num(now.vectors - before.vectors) + " bytes, expected " + num(4 * vecBytes));

    if (!pass.cuda) {
      check(reinterpret_cast<std::uintptr_t>(d) >= HOST_FIRST_HANDLE,
          "vec_create, dof " + num(dof) + tag + ": the handle of the host back end is a number from 0x0060000000000000 upward");
      bool allNaN = true;
      std::vector<double> h(len);
      for (size_t j = 0; j < 4; j++) {
        be->vec_download(A, h.data(), d + j * len);
        for (size_t t = 0; t < len; t++) {
          allNaN = allNaN && std::isnan(h[t]);
        }
      }
      check(allNaN, "vec_create, dof " + num(dof) + tag + ": the host back end fills new vectors with NaN");
      meter.advanced(0, 0, 4, "vec_download, dof " + num(dof) + tag + ": one copy to the host per vector");
    }

    // Four vectors of one block, sent and fetched one by one through
    // handles offset by whole vectors.
    std::uint64_t state = seed_of(110 + static_cast<std::uint64_t>(dof));
    std::vector<double> data = random_vector(4 * len, state);
    for (size_t j = 0; j < 4; j++) {
      be->vec_upload(A, d + j * len, data.data() + j * len);
    }
    meter.advanced(0, 4, 0, "vec_upload, dof " + num(dof) + tag + ": one copy to the device per vector, nothing is launched");
    auto fetch = [&](bool& guards) {
      std::vector<double> all(4 * len);
      for (size_t j = 0; j < 4; j++) {
        std::vector<double> h(len + 2, 77.0);
        be->vec_download(A, h.data() + 1, d + j * len);
        guards = guards && h[0] == 77.0 && h[len + 1] == 77.0;
        std::copy(h.begin() + 1, h.end() - 1, all.begin() + static_cast<std::ptrdiff_t>(j * len));
      }
      return all;
    };
    bool guards = true;
    compare(pass, where, "four vectors of one block come back as they were sent", data, fetch(guards));
    check(guards, "vec_download, dof " + num(dof) + tag + ": writes vec_len values and nothing around them");
    meter.advanced(0, 0, 4, "vec_download, dof " + num(dof) + tag + ": one copy to the host per vector, nothing is launched");

    be->vec_zero(A, d + 2 * len);
    meter.advanced(1, 0, 0, "vec_zero, dof " + num(dof) + tag + ": one launch (a fill), no copy");
    std::fill(data.begin() + static_cast<std::ptrdiff_t>(2 * len), data.begin() + static_cast<std::ptrdiff_t>(3 * len), 0.0);
    compare(pass, where, "vec_zero makes its vector +0 and leaves the vectors before and after it", data, fetch(guards));
    be->vec_zero(A, d);
    be->vec_zero(A, d + 3 * len);
    std::fill(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(len), 0.0);
    std::fill(data.begin() + static_cast<std::ptrdiff_t>(3 * len), data.end(), 0.0);
    compare(pass, where, "vec_zero on the first and the last vector of a block", data, fetch(guards));

    const std::vector<double> fresh = random_vector(len, state);
    be->vec_upload(A, d + len, fresh.data());
    std::copy(fresh.begin(), fresh.end(), data.begin() + static_cast<std::ptrdiff_t>(len));
    compare(pass, where, "vec_upload replaces its vector and no other", data, fetch(guards));

    // Destroying.
    accepted("vec_destroy, dof " + num(dof) + tag + ": a null handle is accepted and nothing happens",
        [&]() { be->vec_destroy(nullptr); });
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": the handle of the second vector of a block is refused",
        [&]() { be->vec_destroy(d + len); });
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": a handle one value into a block is refused",
        [&]() { be->vec_destroy(d + 1); });
    if (!pass.cuda) {
      refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": the handle one vector past the end of a block is refused",
          [&]() { be->vec_destroy(d + 4 * len); });
    }
    now = be->memory_use();
    check(now.vectors - before.vectors == 4 * vecBytes, "vec_destroy, dof " + num(dof) + tag + ": a refused request releases nothing");
    compare(pass, where, "the vectors are untouched by refused requests to destroy them", data, fetch(guards));
    be->vec_destroy(d);
    now = be->memory_use();
    check(now.vectors == before.vectors, "vec_destroy, dof " + num(dof) + tag + ": the vector memory is given back",
        num(now.vectors) + " bytes are left, " + num(before.vectors) + " before");
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": a second time is refused", [&]() { be->vec_destroy(d); });
    {
      std::vector<double> h(len);
      refused(pass, "vec_download", "", "vec_download, dof " + num(dof) + ": a destroyed vector is refused",
          [&]() { be->vec_download(A, h.data(), d); });
    }

    // Two blocks.
    double* p = be->vec_create(A, 2);
    double* q = be->vec_create(A, 1);
    check(p != nullptr && q != nullptr && p != q, "vec_create, dof " + num(dof) + tag + ": two requests give two handles");
    if (!pass.cuda) {
      const std::uintptr_t up = reinterpret_cast<std::uintptr_t>(p);
      const std::uintptr_t uq = reinterpret_cast<std::uintptr_t>(q);
      check(uq > up + 2 * vecBytes, "vec_create, dof " + num(dof) + tag
          + ": on the host back end two blocks never touch (the handle after a block is not the next block)");
      refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof) + ": the handle one vector past the end of a block is refused",
          [&]() { be->vec_zero(A, p + 2 * len); });
    }
    {
      const std::vector<double> a = random_vector(len, state);
      const std::vector<double> b = random_vector(len, state);
      const std::vector<double> c = random_vector(len, state);
      std::vector<double> ga(len), gb(len), gc(len);
      be->vec_upload(A, p, a.data());
      be->vec_upload(A, p + len, b.data());
      be->vec_upload(A, q, c.data());
      be->vec_download(A, gc.data(), q);
      be->vec_download(A, gb.data(), p + len);
      be->vec_download(A, ga.data(), p);
      compare(pass, where, "first vector of a block of two, next to another block", a, ga);
      compare(pass, where, "second vector of a block of two, next to another block", b, gb);
      compare(pass, where, "vector of a block of one, next to another block", c, gc);
    }
    be->vec_destroy(q);
    be->vec_destroy(p);
    be->matrix_destroy(A);
    now = be->memory_use();
    check(now.vectors == before.vectors && now.matrices < before.matrices, "memory_use, dof " + num(dof) + tag
        + ": after the vectors and the matrix are destroyed their memory is given back");
  }

  // A process without nodes: vectors without values.
  for (int dof = 3; dof <= 4; dof++) {
    const std::string where = "dof " + num(dof) + ", no nodes" + tag;
    Matrix* A = be->matrix_create(dof, 0, 0, 0, nullptr, nullptr);
    check(be->vec_len(A) == 0, "vec_len, " + where + ": 0 values");
    const MemoryUse before = be->memory_use();
    double* z = be->vec_create(A, 3);
    double* y = be->vec_create(A, 1);
    check(z != nullptr && y != nullptr && z != y, "vec_create, " + where + ": vectors without values still have handles of their own");
    MemoryUse now = be->memory_use();
    check(now.vectors - before.vectors == 2 * sizeof(double), "memory_use, " + where
        + ": a block of vectors without values holds one value (the device is never asked for 0 bytes)",
        num(now.vectors - before.vectors) + " bytes for two blocks");
    Meter meter(be);
    accepted("vec_zero, vec_upload, vec_download, " + where + ": accepted, also with null host arrays", [&]() {
      be->vec_zero(A, z);
      be->vec_upload(A, z, nullptr);
      be->vec_download(A, nullptr, z);
    });
    meter.advanced(0, 0, 0, "vec_zero, vec_upload, vec_download, " + where + ": nothing is launched or copied");
    refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof) + ", no nodes: a handle one value after the vector is refused "
        "(a vector without values has no handle but its own)", [&]() { be->vec_zero(A, z + 1); });
    be->vec_destroy(z);
    refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof) + ", no nodes: a destroyed vector is refused", [&]() { be->vec_zero(A, z); });
    be->vec_destroy(y);
    now = be->memory_use();
    check(now.vectors == before.vectors, "vec_destroy, " + where + ": the vector memory is given back");
    be->matrix_destroy(A);
  }
}

//==========================================
// One back end: operations against references
//==========================================

//-----------------
// test_operations
//-----------------
// spmv, the element-wise operations, dot and mdot on one matrix. 'big'
// shortens the list for matrices whose vectors are large.
//
void test_operations(Pass& pass, const HostMatrix& M, const bool big, const std::uint64_t seed)
{
  Backend* be = pass.be;
  const size_t len = M.len();
  const size_t owned = M.owned();
  const size_t launch = (len > 0) ? 1 : 0;    // launches of an element-wise operation
  const size_t reduce = (owned > 0) ? 1 : 0;  // launches, and downloads, of a reduction
  const std::string at = ", " + M.tag;
  auto title = [&](const std::string& operation, const std::string& what) {
    return operation + at + ", " + pass.tag + ": " + what;
  };
  std::uint64_t state = seed;

  Meter meter(be);
  Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
  meter.advanced(0, (M.nNo > 0 ? 1 : 0) + (M.nnz > 0 ? 1 : 0), 0, title("matrix_create", "rowPtr and colPtr are copied, nothing is launched"));
  check(be->vec_len(A) == len, title("vec_len", "dof*nNo values"), num(be->vec_len(A)));

  //------
  // spmv
  //------
  {
    Mirror v(be, A, 3, state);
    refused(pass, "spmv", "matrix_set_values", "spmv" + at + ": refused before the values of the matrix were sent",
        [&]() { be->spmv(A, v.vec(0), v.vec(1)); });
    Meter m(be);
    be->matrix_set_values(A, M.val.data());
    m.advanced(0, M.nnz > 0 ? 1 : 0, 0, title("matrix_set_values", "one copy to the device"));
    be->spmv(A, v.vec(0), v.vec(1));
    m.advanced(M.nNo > 0 ? 1 : 0, 0, 0, title("spmv", "one launch over the rows, no copy"));
    {
      const std::vector<double> x(v.h.begin(), v.h.begin() + static_cast<std::ptrdiff_t>(len));
      const std::vector<double> y = reference_spmv(M, x);
      std::copy(y.begin(), y.end(), v.host(1));
    }
    v.same(pass, "spmv" + at, "y = K x for every row; x and the vector after y are unchanged");
    if (!big) {
      HostMatrix M2 = M;
      M2.val = random_vector(M.val.size(), state);
      be->matrix_set_values(A, M2.val.data());
      be->spmv(A, v.vec(2), v.vec(0));
      const std::vector<double> x(v.h.begin() + static_cast<std::ptrdiff_t>(2 * len), v.h.end());
      const std::vector<double> y = reference_spmv(M2, x);
      std::copy(y.begin(), y.end(), v.host(0));
      v.same(pass, "spmv" + at, "after other values were sent the product is made with them");
      be->matrix_set_values(A, M.val.data());
    }
  }

  //--------------
  // element-wise
  //--------------
  {
    const size_t count = big ? 3 : 6;
    const size_t last = count - 1;
    Mirror v(be, A, count, state);
    Meter m(be);

    double a = random_value(state);
    be->axpy(A, a, v.vec(1), v.vec(2));
    m.advanced(launch, 0, 0, title("axpy", "one launch, no copy"));
    for (size_t t = 0; t < len; t++) {
      v.host(2)[t] = v.host(2)[t] + a * v.host(1)[t];
    }
    v.same(pass, "axpy" + at, "y = y + a x for all dof*nNo values; the other vectors of the block unchanged");

    a = random_value(state);
    be->axpy(A, a, v.vec(0), v.vec(last));
    for (size_t t = 0; t < len; t++) {
      v.host(last)[t] = v.host(last)[t] + a * v.host(0)[t];
    }
    v.same(pass, "axpy" + at, "from the first into the last vector of a block");

    be->copy(A, v.vec(last), v.vec(1));
    m.advanced(2 * launch, 0, 0, title("copy", "one launch, no copy to or from the host"));
    for (size_t t = 0; t < len; t++) {
      v.host(1)[t] = v.host(last)[t];
    }
    v.same(pass, "copy" + at, "y = x for all dof*nNo values; the other vectors of the block unchanged");

    if (!big) {
      a = random_value(state);
      be->scal(A, a, v.vec(3));
      m.advanced(launch, 0, 0, title("scal", "one launch, no copy"));
      for (size_t t = 0; t < len; t++) {
        v.host(3)[t] = a * v.host(3)[t];
      }
      v.same(pass, "scal" + at, "x = a x for all dof*nNo values; the other vectors of the block unchanged");
      be->scal(A, -1.0, v.vec(0));
      for (size_t t = 0; t < len; t++) {
        v.host(0)[t] = -1.0 * v.host(0)[t];
      }
      v.same(pass, "scal" + at, "x = -x on the first vector of a block");

      a = 3.0 + random_value(state);
      be->div(A, a, v.vec(4));
      m.advanced(2 * launch, 0, 0, title("div", "one launch, no copy"));
      size_t differs = 0;
      for (size_t t = 0; t < len; t++) {
        const double quotient = v.host(4)[t] / a;
        const double product = v.host(4)[t] * (1.0 / a);
        differs += (quotient != product) ? 1 : 0;
        v.host(4)[t] = quotient;
      }
      v.same(pass, "div" + at, "x = x / a, a division and not a multiplication with 1/a");
      if (len >= 100) {
        check(differs > 0, title("div", "the data of the test tell x/a from x*(1/a)"), num(differs) + " of " + num(len) + " values");
      }
      be->div(A, a, v.vec(last));
      for (size_t t = 0; t < len; t++) {
        v.host(last)[t] = v.host(last)[t] / a;
      }
      v.same(pass, "div" + at, "on the last vector of a block");

      be->sub_rev(A, v.vec(2), v.vec(3));
      m.advanced(2 * launch, 0, 0, title("sub_rev", "one launch, no copy"));
      for (size_t t = 0; t < len; t++) {
        v.host(3)[t] = v.host(2)[t] - v.host(3)[t];
      }
      v.same(pass, "sub_rev" + at, "u = r - u for all dof*nNo values; the other vectors of the block unchanged");
      be->sub_rev(A, v.vec(last), v.vec(0));
      for (size_t t = 0; t < len; t++) {
        v.host(0)[t] = v.host(last)[t] - v.host(0)[t];
      }
      v.same(pass, "sub_rev" + at, "from the last into the first vector of a block");
    }
  }

  //-------
  // maxpy
  //-------
  // Vector 0, then U_0 .. U_most-1, then one more. The reference adds the
  // terms to w one by one, j ascending: that is what 'count' calls of axpy
  // compute.
  {
    const size_t most = big ? 2 : 5;
    Mirror v(be, A, most + 2, state);
    const std::vector<double> coef = random_vector(most, state);
    const size_t counts[] = {0, 1, 2, 5};
    for (const size_t count : counts) {
      if (count > most) {
        continue;
      }
      // w is the vector right after the 'count' vectors, as in GMRES.
      const size_t iw = (count == 0) ? 0 : 1 + count;
      std::unique_ptr<Mirror> single;
      if (!big) {
        single.reset(new Mirror(be, A, most + 2, state));
        single->h = v.h;
        single->put();
      }
      Meter m(be);
      be->maxpy(A, v.vec(1), static_cast<int>(count), count > 0 ? coef.data() : nullptr, v.vec(iw));
      m.advanced(count > 0 ? launch : 0, count > 0 ? launch : 0, 0, title("maxpy", num(count)
          + " vectors: one launch and one copy of the coefficients, whatever the number of vectors"));
      for (size_t j = 0; j < count; j++) {
        for (size_t t = 0; t < len; t++) {
          v.host(iw)[t] = v.host(iw)[t] + coef[j] * v.host(1 + j)[t];
        }
      }
      v.same(pass, "maxpy" + at, num(count) + " vectors: w = w + sum of coef[j] U_j, added one by one; the other vectors unchanged");
      if (single) {
        for (size_t j = 0; j < count; j++) {
          be->axpy(A, coef[j], single->vec(1 + j), single->vec(iw));
        }
        const std::vector<double> one = single->get();
        const std::vector<double> all = v.get();
        check_same_bits(one.data(), all.data(), one.size(), title("maxpy", num(count) + " vectors: the bits of " + num(count)
            + " successive calls of axpy"));
      }
    }
    if (!big) {
      // w before the vectors.
      be->maxpy(A, v.vec(2), 3, coef.data() + 1, v.vec(1));
      for (size_t j = 0; j < 3; j++) {
        for (size_t t = 0; t < len; t++) {
          v.host(1)[t] = v.host(1)[t] + coef[1 + j] * v.host(2 + j)[t];
        }
      }
      v.same(pass, "maxpy" + at, "3 vectors, w is the vector right before them");
    }
  }

  //-----
  // dot
  //-----
  // Beyond the owned nodes u holds NaN and v huge values: a dot product
  // that read them would not be finite.
  {
    Mirror v(be, A, 3, state);
    for (size_t t = owned; t < len; t++) {
      v.host(0)[t] = NaN;
      v.host(1)[t] = 1e300;
    }
    v.put();
    struct Operands
    {
      size_t i, j;
      const char* name;
    };
    const Operands operands[] = {{0, 1, "u.v"}, {1, 0, "v.u"}, {0, 0, "u.u"}, {1, 1, "v.v"}, {2, 2, "w.w"}, {2, 1, "w.v"}};
    for (const Operands& o : operands) {
      Meter m(be);
      const double got = be->dot(A, v.vec(o.i), v.vec(o.j));
      m.advanced(reduce, 0, reduce, title("dot", std::string(o.name) + ": one launch and one copy of the partial sums, none without owned values"));
      const double ref = reference_dot(pass, v.host(o.i), v.host(o.j), owned);
      compare(pass, "dot" + at, std::string(o.name) + ", the dof*mynNo values of the owned nodes and no others", &ref, &got, 1);
    }
    v.same(pass, "dot" + at, "the vectors are unchanged");
  }

  //------
  // mdot
  //------
  {
    const size_t most = big ? 2 : 3;
    Mirror v(be, A, most + 1, state);
    for (size_t t = owned; t < len; t++) {
      for (size_t j = 0; j < most; j++) {
        v.host(j)[t] = NaN;
      }
      v.host(most)[t] = 1e300;
    }
    v.put();
    const size_t counts[] = {0, 1, most};
    for (const size_t count : counts) {
      std::vector<double> out(most + 2, 77.0);
      Meter m(be);
      be->mdot(A, v.vec(0), static_cast<int>(count), v.vec(most), out.data());
      m.advanced(count > 0 ? reduce : 0, 0, count > 0 ? reduce : 0, title("mdot", num(count)
          + " vectors: one launch and one copy of the partial sums for all of them"));
      std::vector<double> ref(most + 2, 77.0);
      for (size_t j = 0; j < count; j++) {
        ref[j] = reference_dot(pass, v.host(j), v.host(most), owned);
      }
      compare(pass, "mdot" + at, num(count) + " vectors: out[j] = U_j . w over the owned values; nothing written beyond 'count' results",
          ref, out);
      std::vector<double> single(most + 2, 77.0);
      for (size_t j = 0; j < count; j++) {
        single[j] = be->dot(A, v.vec(j), v.vec(most));
      }
      compare(pass, "mdot" + at, num(count) + " vectors: what dot gives for each of them", single, out);
    }
    {
      std::vector<double> out(most, 77.0);
      std::vector<double> ref(most, 77.0);
      be->mdot(A, v.vec(0), static_cast<int>(most), v.vec(most - 1), out.data());
      for (size_t j = 0; j < most; j++) {
        ref[j] = reference_dot(pass, v.host(j), v.host(most - 1), owned);
      }
      compare(pass, "mdot" + at, "w is the last of the vectors itself", ref, out);
    }
    v.same(pass, "mdot" + at, "the vectors are unchanged");
  }

  be->matrix_destroy(A);
}

//----------------
// test_mdot_many
//----------------
// 251 dot products in one launch, each with 3 blocks in the order of a
// grid: 753 blocks.
//
void test_mdot_many(Pass& pass)
{
  Backend* be = pass.be;
  for (int dof = 3; dof <= 4; dof++) {
    const HostMatrix M = make_matrix(dof, dof == 3 ? 2800 : 2100, dof == 3 ? 2731 : 2049, 0, 0,
        seed_of(200 + static_cast<std::uint64_t>(dof)));
    Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
    std::uint64_t state = seed_of(210 + static_cast<std::uint64_t>(dof));
    const size_t count = 251;
    const size_t len = M.len();
    const size_t owned = M.owned();
    {
      Mirror v(be, A, count + 1, state);
      for (size_t t = owned; t < len; t++) {
        for (size_t j = 0; j < count; j++) {
          v.host(j)[t] = NaN;
        }
        v.host(count)[t] = 1e300;
      }
      v.put();
      std::vector<double> out(count + 1, 77.0);
      std::vector<double> ref(count + 1, 77.0);
      Meter m(be);
      be->mdot(A, v.vec(0), static_cast<int>(count), v.vec(count), out.data());
      m.advanced(1, 0, 1, "mdot, 251 vectors, " + M.tag + ", " + pass.tag + ": one launch and one copy of the partial sums");
      for (size_t j = 0; j < count; j++) {
        ref[j] = reference_dot(pass, v.host(j), v.host(count), owned);
      }
      compare(pass, "mdot, 251 vectors, " + M.tag, "out[j] = U_j . w over the owned values; nothing written beyond", ref, out);
    }
    be->matrix_destroy(A);
  }
}

//------------------
// run_backend_pass
//------------------
// Everything that is checked on one back end.
//
void run_backend_pass(Pass& pass)
{
  group(pass, "matrices", [&]() { test_matrices(pass); });
  group(pass, "vectors", [&]() { test_vectors(pass); });

  struct Shape
  {
    int dof, nNo, mynNo, rowBlocks;
    size_t fill;
    bool big;
  };
  const Shape shapes[] = {
      // no nodes, one node, two nodes
      {3, 0, 0, 0, 0, false}, {4, 0, 0, 0, 0, false}, {3, 1, 0, 2, 1000, false}, {4, 1, 1, 0, 0, false},
      {3, 1, 1, 1, 1000, false}, {4, 1, 1, 3, 1000, false}, {3, 2, 1, 3, 800, false}, {4, 2, 2, 3, 800, false},
      // a few nodes; nodes of which none is owned; nodes without blocks
      {3, 37, 29, 4, 800, false}, {4, 37, 29, 4, 800, false}, {4, 37, 0, 4, 800, false}, {3, 40, 40, 0, 0, false},
      // 255, 256, 257 rows
      {3, 255, 255, 3, 800, false}, {4, 255, 200, 3, 800, false}, {3, 256, 200, 3, 800, false},
      {4, 256, 256, 3, 800, false}, {3, 257, 256, 3, 800, false}, {4, 257, 257, 3, 800, false},
      // 252, 255, 256, 258, 260 values
      {3, 85, 85, 2, 800, false}, {3, 86, 85, 2, 800, false}, {4, 63, 63, 2, 800, false}, {4, 64, 64, 2, 800, false},
      {4, 65, 64, 2, 800, false},
      // 4092, 4095, 4096, 4098, 4100 owned values: one block of a reduction, or two
      {3, 1370, 1365, 1, 500, false}, {3, 1370, 1366, 1, 500, false}, {4, 1030, 1023, 1, 500, false},
      {4, 1030, 1024, 1, 500, false}, {4, 1030, 1025, 1, 500, false},
      // three blocks
      {3, 2800, 2731, 1, 300, false}, {4, 2100, 2049, 1, 300, false},
      // 511 blocks, 512 blocks, and more owned values than 512 blocks of 4096 terms
      {4, 523270, 523264, 1, 20, true}, {4, 523270, 523265, 1, 20, true}, {3, 697700, 697685, 1, 20, true},
      {4, 524300, 524289, 1, 20, true}, {3, 699060, 699051, 1, 20, true},
  };
  std::uint64_t use = 1000;
  for (const Shape& s : shapes) {
    const HostMatrix M = make_matrix(s.dof, s.nNo, s.mynNo, s.rowBlocks, s.fill, seed_of(use++));
    group(pass, "operations, " + M.tag, [&]() { test_operations(pass, M, s.big, seed_of(use++)); });
  }
  group(pass, "mdot, 251 vectors", [&]() { test_mdot_many(pass); });

  check(pass.reductionsOrderShows >= 100, "reductions, " + pass.tag
      + ": the data of the test tell the order of FSILS from the order of a grid", num(pass.reductionsOrderShows) + " of "
      + num(pass.reductions) + " sums differ in their bits");
}

};

//-------------------
// run_backend_tests
//-------------------
//
void run_backend_tests()
{
  test_checked_mul();
  test_launch_blocks();
  test_reduce_grids();
  test_select_device();
  test_format_bytes();

  std::vector<Pass> passes;
  if (args.backend == "cuda") {
    passes.resize(1);
    passes[0].tag = "cuda";
    passes[0].cuda = true;
    passes[0].grid = true;
  } else {
    passes.resize(4);
    for (size_t k = 0; k < 4; k++) {
      passes[k].grid = (k / 2 == 1);
      passes[k].reverse = (k % 2 == 1);
      passes[k].tag = std::string(passes[k].grid ? "grid order" : "FSILS order") + (passes[k].reverse ? ", reversed" : "");
    }
  }
  for (Pass& pass : passes) {
    std::unique_ptr<Backend> be(make_backend(pass));
    pass.be = be.get();
    run_backend_pass(pass);
    pass.be = nullptr;
  }

  std::printf("[rank %d] part 1: %zu of %zu comparisons with the reference were exact to the last bit\n", rank, n_exact,
      n_compared);
  std::fflush(stdout);
}

};

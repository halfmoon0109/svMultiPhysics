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
// see more data. With --backend cuda each process uses the device the
// solver would give it (see local_rank in fsils_dev_test.h).
//
// Under the address sanitizer run with
//   ASAN_OPTIONS=allocator_may_return_null=1
// or the check of an allocation that has to fail is not run (the sanitizer
// would end the program there).

#include "fsils_dev_test.h"

#include "fsils_dev.h"
#include "fsils_dev_backend.h"

#include <algorithm>
#include <cerrno>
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

// Where the host back ends of a process start to number their handles, and
// the page in whose multiples they step (fsils_dev_host.cpp).
const std::uintptr_t HOST_FIRST_HANDLE = 0x0060000000000000ull;
const std::uintptr_t HOST_HANDLE_PAGE = 4096;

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
// it: a std::runtime_error whose text starts with
// "[fsils_dev <back end>] <operation>: " and contains 'part' (what was
// wrong; may be empty).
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
  const std::string start = head + " " + operation + ": ";
  if (text.compare(0, start.size(), start) != 0) {
    return check(false, name, "the error does not start with '" + start + "': " + text);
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

  // Forgets what was counted since the last look.
  void restart()
  {
    at = be->counters();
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

// A seed that differs from process to process and from use to use, and
// with --seed N from run to run.
std::uint64_t seed_of(const std::uint64_t use)
{
  return seeded(0x5DEECE66Dull * (use + 1) + 0x9E3779B9ull * static_cast<std::uint64_t>(rank));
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

// True if fn() throws a std::runtime_error whose text starts with 'head'.
bool helper_head(const std::string& head, const std::string& name, const std::function<void()>& fn)
{
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string text = e.what();
    return check(text.compare(0, head.size(), head) == 0, name, text);
  } catch (...) {
    return check(false, name, "something other than std::runtime_error was thrown");
  }
  return check(false, name, "the request was accepted");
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

  // A back end hands the size helpers its name, so that their refusals
  // start as its own errors do: "[fsils_dev <back end>] <operation>: ".
  using fsils_dev::refusal_head;
  check(refusal_head("spy", "op") == "[fsils_dev spy] op: ", "refusal_head: back end and operation, '[fsils_dev spy] op: '",
      refusal_head("spy", "op"));
  check(refusal_head("", "op") == "[fsils_dev] op: ", "refusal_head: without a back end, '[fsils_dev] op: '",
      refusal_head("", "op"));
  helper_head("[fsils_dev spy] op_k: ", "checked_mul: with the name of a back end the refusal starts with it",
      [&]() { checked_mul(half, half, "op_k", "spy"); });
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
  check(launch_blocks(most, "op") == GRID_MAX_BLOCKS,
      "launch_blocks: (2^31-1)*256 entries fill the largest grid, 2^31-1 blocks");
  check(launch_blocks(most - 255, "op") == GRID_MAX_BLOCKS, "launch_blocks: (2^31-2)*256 + 1 entries need 2^31-1 blocks");
  check(launch_blocks(most - 256, "op") == GRID_MAX_BLOCKS - 1, "launch_blocks: (2^31-2)*256 entries need 2^31-2 blocks");
  helper_refuses("op_e", "launch_blocks: (2^31-1)*256 + 1 entries are refused, a grid has no 2^31 blocks",
      [&]() { launch_blocks(most + 1, "op_e"); });
  helper_refuses("op_f", "launch_blocks: 2^64-1 entries are refused",
      [&]() { launch_blocks(std::numeric_limits<size_t>::max(), "op_f"); });
  helper_head("[fsils_dev spy] op_l: ", "launch_blocks: with the name of a back end the refusal starts with it",
      [&]() { launch_blocks(most + 1, "op_l", "spy"); });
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
  const size_t terms[] = {0, 1, 255, 256, 4095, 4096, 4097, 8192, 8193, 511 * 4096, 511 * 4096 + 1,
      512 * 4096, 512 * 4096 + 1, 1000 * 4096, static_cast<size_t>(1) << 40, top - 1, top};
  for (const size_t n : terms) {
    size_t expected = n / GRID_BLOCK_TERMS + (n % GRID_BLOCK_TERMS != 0 ? 1 : 0);
    expected = std::min(std::max(expected, static_cast<size_t>(1)), GRID_MAX_SEG_BLOCKS);
    const ReduceGrid g = device_reduce_grid(n);
    check(g.segBlocks == expected && g.threads == GRID_THREADS, "device_reduce_grid: segments of up to "
        + num(n) + " terms get " + num(expected) + " blocks of 256 threads each", "got " + num(g.segBlocks) + " blocks of "
        + num(g.threads) + " threads");
  }

  const ReduceGrid widest{GRID_MAX_SEG_BLOCKS, GRID_THREADS};
  const ReduceGrid single{1, GRID_THREADS};
  check(reduce_blocks(0, widest, "op") == 0, "reduce_blocks: no segments, no blocks");
  check(reduce_blocks(1, single, "op") == 1, "reduce_blocks: 1 segment of 1 block");
  check(reduce_blocks(251, widest, "op") == 128512, "reduce_blocks: 251 segments of 512 blocks are 128512 blocks");
  check(reduce_blocks(4194303, widest, "op") == 2147483136, "reduce_blocks: 4194303 segments of 512 blocks fit into a grid");
  check(reduce_blocks(GRID_MAX_BLOCKS, single, "op") == GRID_MAX_BLOCKS,
      "reduce_blocks: 2^31-1 segments of 1 block fit into a grid");
  helper_refuses("op_g", "reduce_blocks: 4194304 segments of 512 blocks are 2^31 blocks and refused",
      [&]() { reduce_blocks(4194304, widest, "op_g"); });
  helper_refuses("op_h", "reduce_blocks: 2^31 segments of 1 block are refused",
      [&]() { reduce_blocks(GRID_MAX_BLOCKS + 1, single, "op_h"); });
  helper_refuses("op_i", "reduce_blocks: a number of blocks beyond 64 bits is refused, not wrapped",
      [&]() { reduce_blocks(top / 2, ReduceGrid{4, GRID_THREADS}, "op_i"); });
  helper_refuses("op_j", "reduce_blocks: 2^55 segments of 512 blocks (2^64 blocks, 0 in 64 bits) are refused",
      [&]() { reduce_blocks(static_cast<size_t>(1) << 55, widest, "op_j"); });
  helper_head("[fsils_dev spy] op_m: ", "reduce_blocks: with the name of a back end the refusal of 2^31 blocks starts with it",
      [&]() { reduce_blocks(4194304, widest, "op_m", "spy"); });
  helper_head("[fsils_dev spy] op_n: ",
      "reduce_blocks: with the name of a back end the refusal of a number beyond 64 bits starts with it",
      [&]() { reduce_blocks(static_cast<size_t>(1) << 55, widest, "op_n", "spy"); });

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
    check_same_bits(partial + 3, one, 3, "combine_partials: with one block per segment the sum is the block sum");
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
      && select_device(options(-1, 2, 3), 2) == 1,
      "select_device: 3 processes on 2 devices: 0, 0, 1 (local_rank * devices / local_size)");
  check(select_device(options(-1, 0, 2), 8) == 0 && select_device(options(-1, 1, 2), 8) == 4,
      "select_device: 2 processes on 8 devices: 0 and 4");
  check(select_device(options(-1, 5, 6), 6) == 5 && select_device(options(-1, 2, 6), 6) == 2,
      "select_device: as many processes as devices: one each");
  check(select_device(options(-1, 2000000000, 2147483647), 8) == 7,
      "select_device: local rank 2000000000 of 2147483647 on 8 devices is device 7 (the product needs 64 bits)");
  check(select_device(options(2, 0, 1), 4) == 2 && select_device(options(3, 7, 48), 4) == 3
      && select_device(options(0, 0, 1), 1) == 0, "select_device: a device that was asked for is used");
  check(select_device(options(1, -5, 0), 2) == 1,
      "select_device: a device that was asked for does not depend on the local rank");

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
  o.node_size = 96;
  const std::string none = fsils_dev::cuda_init_context(-1, 0, o);
  check(none.find("no CUDA device") != std::string::npos && none.find("local rank 3 of 48") != std::string::npos,
      "cuda_init_context: before a device is chosen the text says so, with the local rank", none);
  const std::string some = fsils_dev::cuda_init_context(2, 4, o);
  check(some.find("device 2 of 4") != std::string::npos && some.find("local rank 3 of 48") != std::string::npos,
      "cuda_init_context: afterwards it names the device and the local rank", some);
  const std::string first = fsils_dev::cuda_init_context(0, 1, o);
  check(first.find("device 0 of 1") != std::string::npos && first.find("no CUDA device") == std::string::npos,
      "cuda_init_context: device 0 is a device that was chosen", first);
  // The identity of a device: its place on the PCI bus and its 16 bytes,
  // in the notation of nvidia-smi. The bytes are written in their order,
  // each with two digits, also those above 127 and below 16.
  unsigned char uuid[16];
  for (int k = 0; k < 16; k++) {
    uuid[k] = static_cast<unsigned char>(0x5b + 11 * k);
  }
  uuid[2] = 0x00;
  uuid[5] = 0x0a;
  uuid[9] = 0xff;
  const std::string identity = fsils_dev::cuda_device_identity(9, 1, 0, uuid);
  check(identity == "00000009:01:00.0 UUID 5b66007c-870a-9da8-b3ff-c9d4dfeaf500",
      "cuda_device_identity: PCI domain, bus and device in hexadecimal as nvidia-smi writes them, then the 16 bytes in their order", identity);
  const std::string identity2 = fsils_dev::cuda_device_identity(0x1a2b, 0xaf, 0x1e, uuid);
  check(identity2.compare(0, 16, "00001A2B:AF:1E.0") == 0, "cuda_device_identity: bus and device above 9 are written with capital letters, "
      "the domain with eight digits", identity2);
  uuid[15] = 0xf6;
  const std::string otherByte = fsils_dev::cuda_device_identity(9, 1, 0, uuid);
  uuid[15] = 0x00;
  const std::string otherBus = fsils_dev::cuda_device_identity(9, 2, 0, uuid);
  check(otherByte != identity && otherBus != identity && otherByte.size() == identity.size() && otherBus.size() == identity.size(),
      "cuda_device_identity: another last byte or another bus is another identity of the same length", otherByte + " / " + otherBus);

  const std::string line = fsils_dev::cuda_device_line(2, 4, "Model X", 8, 6, identity, static_cast<size_t>(3) << 30,
      static_cast<size_t>(1) << 34, o);
  check(line.find("device 2 of 4") != std::string::npos && line.find("Model X") != std::string::npos
      && line.find("8.6") != std::string::npos && line.find("3.00 GiB of 16.00 GiB") != std::string::npos
      && line.find("local rank 3 of 48 among the processes of the node that see the same devices (96 on the node)") != std::string::npos
      && line.find(identity) != std::string::npos && line.find("waiting") == std::string::npos && line.find('\n') == std::string::npos,
      "cuda_device_line: device, model, capability, identity, free of total memory, local rank among the processes that see the same devices, "
      "the number of processes of the node; one line", line);
  o.sync = true;
  check(fsils_dev::cuda_device_line(2, 4, "Model X", 8, 6, identity, 1, 2, o).find("waiting after every launch") != std::string::npos,
      "cuda_device_line: with Options::sync the line says that the back end waits after every launch");
  const std::string kernels = fsils_dev::cuda_kernels_context(2, 4, "Model X", 8, 6, "80,90", o);
  check(kernels.find(some) == 0 && kernels.find("Model X of compute capability 8.6") != std::string::npos
      && kernels.find("built for the compute capabilities 80,90") != std::string::npos && kernels.find('\n') == std::string::npos,
      "cuda_kernels_context: the text of a failed first launch starts as that of a device that cannot be used and names the model, the "
      "capability of the device and the capabilities the kernels were built for", kernels);

  // What is added to the error of an allocation the device refused.
  const std::string refused = fsils_dev::cuda_alloc_note(static_cast<size_t>(5) << 29, 2, 4, "Model X", identity, true,
      static_cast<size_t>(3) << 28, static_cast<size_t>(1) << 34);
  check(refused == " (2.50 GiB were asked of CUDA device 2 of 4 (Model X, " + identity + "), which had 768.00 MiB of 16.00 GiB free at that moment)",
      "cuda_alloc_note: how much was asked of which device and how much it had free", refused);
  const std::string unknown = fsils_dev::cuda_alloc_note(4096, 0, 1, "Model X", identity, false, 123, 456);
  check(unknown == " (4.00 KiB were asked of CUDA device 0 of 1 (Model X, " + identity + "), which could not say how much it had free)",
      "cuda_alloc_note: when the device cannot say how much it has free, the text says so and gives no numbers", unknown);
}

//=====================================================
// The three templates of the kernels, and far offsets
//=====================================================

//----------------
// test_templates
//----------------
// for_thread, reduce_thread_sum and reduce_tree_step: what one thread does.
//
void test_templates()
{
  using fsils_dev::for_thread;
  using fsils_dev::reduce_thread_sum;
  using fsils_dev::reduce_tree_step;

  // for_thread: thread 'thread' of block 'block' handles the entry
  // block*threads + thread, if there is one.
  struct Mark
  {
    size_t* entry;
    size_t* calls;

    void operator()(const size_t t) const
    {
      *entry = t;
      (*calls)++;
    }
  };
  size_t entry = 0;
  size_t calls = 0;
  for_thread(Mark{&entry, &calls}, 1000, 3, 256, 5);
  check(calls == 1 && entry == 773, "for_thread: thread 5 of block 3 handles entry 3*256 + 5", num(entry));
  calls = 0;
  for_thread(Mark{&entry, &calls}, 1000, 3, 7, 5);
  check(calls == 1 && entry == 26, "for_thread: with 7 threads per block thread 5 of block 3 handles entry 26", num(entry));
  calls = 0;
  for_thread(Mark{&entry, &calls}, 774, 3, 256, 5);
  check(calls == 1 && entry == 773, "for_thread: the last entry of a range is handled");
  calls = 0;
  for_thread(Mark{&entry, &calls}, 773, 3, 256, 5);
  for_thread(Mark{&entry, &calls}, 0, 0, 256, 0);
  check(calls == 0, "for_thread: a thread whose entry is not in the range does nothing");
  const size_t farBlock = GRID_MAX_BLOCKS - 1;
  const size_t farEntry = farBlock * 256 + 255;
  calls = 0;
  for_thread(Mark{&entry, &calls}, farEntry + 1, farBlock, 256, 255);
  check(calls == 1 && entry == farEntry,
      "for_thread: thread 255 of block 2^31-2 handles entry 549755813631 (64 bits)", num(entry));
  calls = 0;
  for_thread(Mark{&entry, &calls}, farEntry, farBlock, 256, 255);
  check(calls == 0, "for_thread: with 549755813631 entries that thread does nothing");

  // reduce_thread_sum: the blocks [s*segBlocks, (s+1)*segBlocks) work on
  // segment s; thread t of the b-th of them starts at term b*threads + t
  // and steps by segBlocks*threads.
  struct Probe
  {
    size_t* seen;

    double operator()(const size_t seg, const size_t first, const size_t stride) const
    {
      seen[0] = seg;
      seen[1] = first;
      seen[2] = stride;
      return 1.5;
    }
  };
  size_t seen[3] = {0, 0, 0};
  double r = reduce_thread_sum(Probe{seen}, 3, 7, 256, 5);
  check(r == 1.5 && seen[0] == 2 && seen[1] == 261 && seen[2] == 768,
      "reduce_thread_sum: block 7 of a grid with 3 blocks per segment is block 1 of segment 2: thread 5 starts at term 261, stride 768",
      num(seen[0]) + ", " + num(seen[1]) + ", " + num(seen[2]));
  r = reduce_thread_sum(Probe{seen}, 1, 4, 1, 0);
  check(r == 1.5 && seen[0] == 4 && seen[1] == 0 && seen[2] == 1,
      "reduce_thread_sum: one block of one thread per segment: every term from 0 with stride 1 (the order of FSILS)");
  r = reduce_thread_sum(Probe{seen}, 512, GRID_MAX_BLOCKS - 1, 256, 255);
  check(seen[0] == 4194303 && seen[1] == 510 * 256 + 255 && seen[2] == 131072,
      "reduce_thread_sum: the last block of the largest grid with 512 blocks per segment: segment 4194303, term 130815, stride 131072");
  const size_t wide = static_cast<size_t>(1) << 30;
  r = reduce_thread_sum(Probe{seen}, wide, GRID_MAX_BLOCKS - 1, 256, 255);
  check(seen[0] == 1 && seen[1] == (wide - 2) * 256 + 255 && seen[2] == wide * 256,
      "reduce_thread_sum: 2^30 blocks per segment: first term and stride beyond 2^32 (64 bits)",
      num(seen[1]) + ", " + num(seen[2]));

  // reduce_tree_step: the lower 'width' threads each add the sum 'width'
  // above. All levels, threads ascending or descending, give the tree of
  // grid_sum().
  {
    double sums[8] = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0};
    for (size_t t = 0; t < 8; t++) {
      reduce_tree_step(sums, 4, t);
    }
    const double expected[8] = {17.0, 34.0, 68.0, 136.0, 16.0, 32.0, 64.0, 128.0};
    check_same_bits(expected, sums, 8,
        "reduce_tree_step: with width 4 the sums 0..3 take the sums 4..7, which stay as they are");
    reduce_tree_step(sums, 2, 2);
    reduce_tree_step(sums, 2, 7);
    check_same_bits(expected, sums, 8, "reduce_tree_step: a thread at or above the width does nothing");
  }
  {
    // Of random terms about one set in eight has the same bits as a tree
    // and as a running sum: the terms are drawn until they tell the two
    // apart.
    std::uint64_t state = seed_of(50);
    std::vector<double> terms;
    double expected = 0.0;
    double serial = 0.0;
    for (int draw = 0; draw < 100 && (draw == 0 || expected == serial); draw++) {
      terms = random_vector(256, state);
      expected = grid_sum(256, 256, [&](const double s, const size_t e) { return s + terms[e]; });
      serial = serial_sum(256, [&](const double s, const size_t e) { return s + terms[e]; });
    }
    for (int descending = 0; descending <= 1; descending++) {
      double sums[256];
      for (size_t t = 0; t < 256; t++) {
        sums[t] = 0.0 + terms[t];
      }
      for (size_t width = 128; width > 0; width /= 2) {
        for (size_t t = 0; t < 256; t++) {
          reduce_tree_step(sums, width, descending ? 255 - t : t);
        }
      }
      check_same_bits(&expected, sums, 1, std::string("reduce_tree_step: the levels 128, 64, ..., 1 over 256 sums, threads ")
          + (descending ? "descending" : "ascending") + ", give the tree of the grid order");
    }
    check(expected != serial, "reduce_tree_step: the data of the test tell the tree from a running sum");
  }
}

#if defined(FSILS_DEV_TEST_POSIX)

#ifndef MAP_ANONYMOUS
  #define MAP_ANONYMOUS MAP_ANON
#endif
#ifndef MAP_NORESERVE
  #define MAP_NORESERVE 0
#endif

//-------
// Space
//-------
// Address space for n values of type T that takes no memory: its pages
// read as zero, and only a page that is written is backed by memory. The
// checks below write a handful of values at offsets no 32-bit number
// reaches.
//
template <class T>
class Space
{
  public:
    explicit Space(const size_t n) : bytes_(n * sizeof(T))
    {
      void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (p != MAP_FAILED) {
        p_ = static_cast<T*>(p);
#if defined(MADV_NOHUGEPAGE)
        // Small pages: a value written takes 4 kB and not 2 MB.
        madvise(p, bytes_, MADV_NOHUGEPAGE);
#endif
      }
    }

    Space(const Space&) = delete;
    Space& operator=(const Space&) = delete;

    ~Space()
    {
      if (p_ != nullptr) {
        munmap(p_, bytes_);
      }
    }

    T* get() const
    {
      return p_;
    }

  private:
    T* p_ = nullptr;
    size_t bytes_;
};

// False, and the check recorded as not run, if the system has not given
// one of the address ranges.
bool reserved(const std::string& name, const std::vector<const void*>& spaces)
{
  for (const void* p : spaces) {
    if (p == nullptr) {
      not_run(name, "the system does not reserve the address space (mmap without reservation was refused)");
      return false;
    }
  }
  return true;
}

//----------------------
// test_far_elementwise
//----------------------
// Axpy, Scal, Div, Copy, SubRev and Maxpy at entries beyond 2^32.
//
void test_far_elementwise()
{
  const std::string name = "kernels beyond 2^32 values, element-wise";
  const size_t two32 = static_cast<size_t>(1) << 32;
  {
    const size_t n = two32 + 1000;
    Space<double> xs(n);
    Space<double> ys(n);
    if (!reserved(name, {xs.get(), ys.get()})) {
      return;
    }
    double* x = xs.get();
    double* y = ys.get();
    const size_t t = two32 + 517;
    const size_t block = t / 256;
    const size_t thread = t % 256;
    const double a = 1.7;
    const double xv = 0.3;
    const double yv = 0.7;
    auto reset = [&]() {
      x[t - 1] = 3.0;
      x[t] = xv;
      x[t + 1] = 5.0;
      y[t - 1] = 7.0;
      y[t] = yv;
      y[t + 1] = 9.0;
    };
    // The neighbours of the entry are as they were, and so is the entry a
    // 32-bit offset would have reached.
    auto others = [&]() {
      return x[t - 1] == 3.0 && x[t + 1] == 5.0 && y[t - 1] == 7.0 && y[t + 1] == 9.0 && x[517] == 0.0 && y[517] == 0.0;
    };
    const std::string at = ": thread " + num(thread) + " of block " + num(block) + " handles entry 2^32 + 517 and no other";

    reset();
    fsils_dev::for_thread(fsils_dev::Axpy{a, x, y}, n, block, 256, thread);
    check(y[t] == yv + a * xv && x[t] == xv && others(), name + ", Axpy" + at);
    reset();
    fsils_dev::for_thread(fsils_dev::Axpy{a, x, y}, t, block, 256, thread);
    check(y[t] == yv && x[t] == xv && others(), name + ", Axpy: with 2^32 + 517 entries that thread does nothing");
    reset();
    fsils_dev::for_thread(fsils_dev::Scal{a, x}, n, block, 256, thread);
    check(x[t] == a * xv && y[t] == yv && others(), name + ", Scal" + at);
    reset();
    fsils_dev::for_thread(fsils_dev::Div{a, x}, n, block, 256, thread);
    check(x[t] == xv / a && y[t] == yv && others(), name + ", Div" + at);
    reset();
    fsils_dev::for_thread(fsils_dev::Copy{x, y}, n, block, 256, thread);
    check(y[t] == xv && x[t] == xv && others(), name + ", Copy" + at);
    reset();
    fsils_dev::for_thread(fsils_dev::SubRev{x, y}, n, block, 256, thread);
    check(y[t] == xv - yv && x[t] == xv && others(), name + ", SubRev" + at);
  }
  {
    // Three vectors of 2^31 + 11 values: vector 2 starts beyond 2^32.
    const size_t len = (static_cast<size_t>(1) << 31) + 11;
    const size_t count = 3;
    Space<double> Us(count * len);
    Space<double> ws(len);
    if (!reserved(name + ", Maxpy", {Us.get(), ws.get()})) {
      return;
    }
    double* U = Us.get();
    double* w = ws.get();
    const size_t t = len - 3;
    const double coef[3] = {0.7, -1.3, 0.9};
    const double u[3] = {0.11, 0.23, -0.37};
    for (size_t j = 0; j < count; j++) {
      U[j * len + t - 1] = 100.0;
      U[j * len + t] = u[j];
      U[j * len + t + 1] = 200.0;
    }
    w[t - 1] = 3.0;
    w[t] = 0.25;
    w[t + 1] = 5.0;
    fsils_dev::Maxpy{U, coef, w, len, count}(t);
    double expected = 0.25;
    for (size_t j = 0; j < count; j++) {
      expected = expected + coef[j] * u[j];
    }
    check(w[t] == expected && w[t - 1] == 3.0 && w[t + 1] == 5.0 && U[2 * len + t] == u[2], name
        + ", Maxpy: entry 2^31 + 8 of w takes the entries of three vectors of 2^31 + 11 values, the last beyond 2^32");
  }
}

//---------------------
// test_far_reductions
//---------------------
// Dot and Mdot with terms beyond 2^33.
//
void test_far_reductions()
{
  const std::string name = "kernels beyond 2^32 values, reductions";
  const size_t n = (static_cast<size_t>(1) << 33) + 3;
  Space<double> us(n);
  Space<double> vs(n);
  if (!reserved(name, {us.get(), vs.get()})) {
    return;
  }
  double* u = us.get();
  double* v = vs.get();
  // A thread of a grid of 512 blocks: every 131072nd term. Its last four
  // terms; the last of them is the last term of the segment.
  const size_t stride = 512 * 256;
  const size_t first = n - 1 - 3 * stride;
  const double uv[4] = {0.3, -0.7, 0.9, 1.1};
  const double vv[4] = {1.3, 0.1, -0.5, 0.7};
  for (size_t k = 0; k < 4; k++) {
    u[first + k * stride] = uv[k];
    v[first + k * stride] = vv[k];
    u[first + k * stride - 1] = 1e300;
    v[first + k * stride - 1] = 1e300;
  }
  double all = 0.0;
  double three = 0.0;
  for (size_t k = 0; k < 4; k++) {
    all = all + uv[k] * vv[k];
    if (k < 3) {
      three = three + uv[k] * vv[k];
    }
  }
  const double gotAll = fsils_dev::Dot{u, v, n}(0, first, stride);
  check(gotAll == all, name
      + ", Dot: the terms 2^33 + 2 - 3*131072, ..., 2^33 + 2 of a segment of 2^33 + 3, added in ascending order");
  const double gotThree = fsils_dev::Dot{u, v, n - 1}(0, first, stride);
  check(gotThree == three, name + ", Dot: with 2^33 + 2 terms the term 2^33 + 2 is not added");

  // Segment 1 of Mdot: a vector that starts at value 2^32 + 1, with 2^31 + 5
  // values of owned nodes.
  const size_t len = (static_cast<size_t>(1) << 32) + 1;
  const size_t owned = (static_cast<size_t>(1) << 31) + 5;
  const size_t start = owned - 1 - 2 * stride;
  double two = 0.0;
  for (size_t k = 0; k < 3; k++) {
    u[len + start + k * stride] = uv[k];
    v[start + k * stride] = vv[k];
    u[start + k * stride] = 1e300;
    if (k < 2) {
      two = two + uv[k] * vv[k];
    }
  }
  const double gotMdot = fsils_dev::Mdot{u, v, len, owned - 1}(1, start, stride);
  check(gotMdot == two, name
      + ", Mdot: segment 1 reads the vector that starts at value 2^32 + 1, up to its owned values and not beyond");
}

//---------------
// test_far_spmv
//---------------
// One row of a matrix whose row, block and column numbers are so large
// that their products with the number of unknowns need 64 bits.
//
void test_far_spmv()
{
  const std::string name = "kernels beyond 2^32 values, SpMV";
  const size_t row = 1500000000;
  const int block = 500000000;
  const int column = 1500000000;
  Space<int> rps(2 * (row + 1));
  Space<int> cps(static_cast<size_t>(block) + 2);
  Space<double> Ks(16 * (static_cast<size_t>(block) + 2));
  Space<double> Us(4 * (static_cast<size_t>(column) + 1));
  Space<double> KUs(4 * (row + 1));
  if (!reserved(name, {rps.get(), cps.get(), Ks.get(), Us.get(), KUs.get()})) {
    return;
  }
  std::uint64_t state = seed_of(60);
  for (int dof = 3; dof <= 4; dof++) {
    // The same row on the host: two blocks, the first with the far column.
    HostMatrix M;
    M.dof = dof;
    M.nNo = 2;
    M.mynNo = 2;
    M.nnz = 2;
    M.rowPtr = {0, 1, 2, 1};
    M.colPtr = {1, 0};
    M.val = random_vector(static_cast<size_t>(2 * dof * dof), state);
    const std::vector<double> x = random_vector(static_cast<size_t>(2 * dof), state);
    const std::vector<double> y = reference_spmv(M, x);

    const size_t nd = static_cast<size_t>(dof);
    const size_t j = static_cast<size_t>(block);
    rps.get()[2 * row] = block;
    rps.get()[2 * row + 1] = block + 1;
    cps.get()[j] = column;
    cps.get()[j + 1] = 12;
    std::copy(M.val.begin(), M.val.end(), Ks.get() + nd * nd * j);
    std::copy(x.begin() + dof, x.end(), Us.get() + nd * static_cast<size_t>(column));
    std::copy(x.begin(), x.begin() + dof, Us.get() + nd * 12);
    double* out = KUs.get() + nd * row;
    for (size_t r = 0; r < nd + 2; r++) {
      (out - 1)[r] = 77.0;
    }
    if (dof == 4) {
      fsils_dev::SpmvBsr4{rps.get(), cps.get(), Ks.get(), Us.get(), KUs.get()}(row);
    } else {
      fsils_dev::SpmvBsr3{rps.get(), cps.get(), Ks.get(), Us.get(), KUs.get()}(row);
    }
    check(bit_differences(y.data(), out, nd) == 0 && out[-1] == 77.0 && out[nd] == 77.0, name + ", dof " + num(dof)
        + ": row 1500000000 with the blocks 500000000 and 500000001, the first in column 1500000000");
  }
}

//----------------
// test_far_faces
//----------------
// BcGather and BcScatter with entry and node numbers near 2^31.
//
void test_far_faces()
{
  const std::string name = "kernels beyond 2^32 values, coupled faces";
  const size_t e0 = 1500000000;       // the first of three gather entries; the scatter entry
  const size_t farNode = 1500000001;  // 4*node and 3*entry need more than 32 bits
  const size_t ncomp = 3;
  const size_t dof = 4;
  Space<int> nodes(e0 + 3);
  Space<int> faces(e0 + 1);
  Space<double> vals(ncomp * (e0 + 3));
  Space<double> Xs(dof * (farNode + 1));
  if (!reserved(name, {nodes.get(), faces.get(), vals.get(), Xs.get()})) {
    return;
  }
  int* node = nodes.get();
  double* val = vals.get();
  double* X = Xs.get();
  std::uint64_t state = seed_of(61);
  const size_t at[3] = {farNode, 5, 1400000000};
  for (size_t k = 0; k < 3; k++) {
    node[e0 + k] = static_cast<int>(at[k]);
    for (size_t i = 0; i < dof; i++) {
      // The unknown beyond ncomp is NaN: it takes no part.
      X[dof * at[k] + i] = (i < ncomp) ? random_value(state) : NaN;
    }
    for (size_t i = 0; i < ncomp; i++) {
      val[ncomp * (e0 + k) + i] = random_value(state);
    }
  }
  const int off[3] = {0, static_cast<int>(e0), static_cast<int>(e0 + 3)};
  double expected = 0.0;
  double middle = 0.0;
  for (size_t k = 0; k < 3; k++) {
    for (size_t i = 0; i < ncomp; i++) {
      expected = expected + val[ncomp * (e0 + k) + i] * X[dof * at[k] + i];
      if (k == 1) {
        middle = middle + val[ncomp * (e0 + k) + i] * X[dof * at[k] + i];
      }
    }
  }
  const fsils_dev::BcGather gather{off, node, val, X, ncomp, dof};
  const double got = gather(1, 0, 1);
  check(got == expected, name
      + ", BcGather: face 1 with the entries 1500000000 to 1500000002, the first for node 1500000001");
  const double gotMiddle = gather(1, 1, 2);
  check(gotMiddle == middle, name + ", BcGather: from its term 1 with stride 2 the face has one term, entry 1500000001");
  check(gather(1, 3, 1) == 0.0 && gather(1, 1000, 7) == 0.0, name
      + ", BcGather: beyond the last entry of the face nothing is added");

  // The scatter entry 1500000000 belongs to face 2 and updates the far node.
  faces.get()[e0] = 2;
  const double coef[3] = {77.0, 77.0, 0.2};
  const double S[3] = {77.0, 77.0, 0.3};
  double before[4];
  double after[4];
  for (size_t i = 0; i < dof; i++) {
    X[dof * farNode + i] = random_value(state);
    before[i] = X[dof * farNode + i];
    after[i] = before[i];
  }
  for (size_t i = 0; i < ncomp; i++) {
    after[i] = before[i] + val[ncomp * e0 + i] * coef[2] * S[2];
  }
  fsils_dev::BcScatter{faces.get(), node, val, coef, S, X, ncomp, dof}(e0);
  check(bit_differences(after, X + dof * farNode, dof) == 0, name
      + ", BcScatter: entry 1500000000 of face 2 updates three unknowns of node 1500000001 and leaves the fourth");
}

//---------------
// test_far_halo
//---------------
// HaloPack and HaloUnpackAdd with position and node numbers near 2^31.
//
void test_far_halo()
{
  const std::string name = "kernels beyond 2^32 values, halo";
  const size_t p = 1500000000;     // buffer position
  const size_t node = 1400000000;  // its node
  const size_t h = 1450000000;     // number of the halo node
  const size_t q = 1300000000;     // where its two positions are listed
  const size_t dof = 4;
  Space<int> idx(p + 1);
  Space<int> hnode(h + 1);
  Space<int> hoff(h + 2);
  Space<int> hpos(q + 2);
  Space<double> Xs(dof * (node + 1));
  Space<double> bufs(dof * (p + 1));
  if (!reserved(name, {idx.get(), hnode.get(), hoff.get(), hpos.get(), Xs.get(), bufs.get()})) {
    return;
  }
  double* X = Xs.get();
  double* buf = bufs.get();
  std::uint64_t state = seed_of(62);
  idx.get()[p] = static_cast<int>(node);
  double x[4];
  for (size_t l = 0; l < dof; l++) {
    x[l] = random_value(state);
    X[dof * node + l] = x[l];
  }
  buf[dof * p - 1] = 77.0;
  fsils_dev::HaloPack{idx.get(), X, buf, dof}(p);
  check(bit_differences(x, buf + dof * p, dof) == 0 && buf[dof * p - 1] == 77.0, name
      + ", HaloPack: position 1500000000 of the buffer takes the unknowns of node 1400000000");

  // The halo node reads the positions p - 9 and p, in this order.
  hnode.get()[h] = static_cast<int>(node);
  hoff.get()[h] = static_cast<int>(q);
  hoff.get()[h + 1] = static_cast<int>(q + 2);
  hpos.get()[q] = static_cast<int>(p - 9);
  hpos.get()[q + 1] = static_cast<int>(p);
  double expected[4];
  for (size_t l = 0; l < dof; l++) {
    X[dof * node + l] = 1.0;
    buf[dof * (p - 9) + l] = 1e-16;
    buf[dof * p + l] = -1.0 + 0.125 * static_cast<double>(l);
    expected[l] = (1.0 + 1e-16) + (-1.0 + 0.125 * static_cast<double>(l));
  }
  fsils_dev::HaloUnpackAdd{hnode.get(), hoff.get(), hpos.get(), buf, X, dof}(h);
  check(bit_differences(expected, X + dof * node, dof) == 0, name
      + ", HaloUnpackAdd: halo node 1450000000 adds the positions 1499999991 and 1500000000 to node 1400000000, in this order");
}

#endif

//-----------------
// test_far_kernels
//-----------------
//
void test_far_kernels()
{
#if defined(FSILS_DEV_TEST_POSIX)
  test_far_elementwise();
  test_far_reductions();
  test_far_spmv();
  test_far_faces();
  test_far_halo();
#else
  not_run("kernels beyond 2^32 values", "this system has no mmap to reserve address space with");
#endif
}

//=====================================================
// The registry of device memory (fsils_dev_backend.h)
//=====================================================

//---------------
// test_registry
//---------------
// Registry: "Every handle that enters an operation is looked up here, with
// the length the operation is going to use."
//
void test_registry()
{
  using fsils_dev::DevBlock;
  using fsils_dev::MemKind;
  using fsils_dev::Registry;
  const std::string at = "Registry: ";
  auto handle = [](const std::uintptr_t h) { return reinterpret_cast<void*>(h); };
  char memory[3];  // three addresses to tell apart

  Registry reg;
  std::uintptr_t start = 7;
  DevBlock block;
  Registry::Entry entry;
  MemoryUse use = reg.use();
  check(reg.size() == 0 && use.vectors == 0 && use.matrices == 0 && use.work == 0
      && reg.find(handle(0x1000), 0, start) == nullptr && !reg.pop(block) && !reg.remove(handle(0x1000), block, entry), at
      + "an empty registry holds nothing, finds nothing and gives nothing");

  // Three blocks; the second begins where the first ends, as two blocks of
  // a device may.
  DevBlock a, b, c;
  a.handle = handle(0x1000);
  a.addr = memory;
  b.handle = handle(0x1040);
  b.addr = memory + 1;
  c.handle = handle(0x3000);
  c.addr = memory + 2;
  reg.add(c, 32, MemKind::matrices, 0);
  reg.add(a, 64, MemKind::vectors, 16);
  reg.add(b, 8, MemKind::work, 0);
  use = reg.use();
  check(reg.size() == 3 && use.vectors == 64 && use.matrices == 32 && use.work == 8, at
      + "the bytes of three blocks are counted by their kind", num(use.vectors) + ", " + num(use.matrices)
      + ", " + num(use.work));

  struct Query
  {
    std::uintptr_t handle;
    size_t bytes;
    int expected;  // 0, 1, 2: block a, b, c; -1: none
    const char* name;
  };
  const size_t top = std::numeric_limits<size_t>::max();
  const Query queries[] = {
      {0x1000, 64, 0, "a whole block"},
      {0x1000, 65, -1, "one byte more than a block"},
      {0x1010, 48, 0, "the end of a block"},
      {0x1010, 49, -1, "a range that leaves its block by one byte"},
      {0x103F, 1, 0, "the last byte of a block"},
      {0x1040, 8, 1, "a block that begins where another ends"},
      {0x1040, 9, -1, "one byte more than the block that begins where another ends"},
      {0x1044, 4, 1, "the second half of the touching block"},
      {0x0FFF, 1, -1, "a handle before the first block"},
      {0x1049, 0, -1, "a handle behind the end of a block"},
      {0x2000, 1, -1, "a handle between two blocks"},
      {0x3010, 16, 2, "the end of the last block"},
      {0x3010, 17, -1, "a range that leaves the last block"},
      {0x3021, 0, -1, "a handle behind the last block"},
      {0x1000, top, -1, "a length of 2^64-1 bytes"},
      {0x1010, top - 8, -1, "a length that wraps around when the offset is added"},
  };
  const std::uintptr_t starts[3] = {0x1000, 0x1040, 0x3000};
  const size_t sizes[3] = {64, 8, 32};
  for (const Query& q : queries) {
    start = 7;
    const Registry::Entry* e = reg.find(handle(q.handle), q.bytes, start);
    bool ok = (q.expected < 0) ? e == nullptr : e != nullptr;
    if (ok && e != nullptr) {
      ok = start == starts[q.expected] && e->bytes == sizes[q.expected] && e->addr == memory + q.expected;
    }
    check(ok, at + "find: " + q.name
        + (q.expected < 0 ? " is not found" : " is found, with the start, size and address of its block"));
  }
  const Registry::Entry* e = reg.find(handle(0x1020), 16, start);
  check(e != nullptr && e->kind == MemKind::vectors && e->unit == 16, at
      + "find: the entry tells kind and vector length of the block");

  check(!reg.remove(handle(0x1010), block, entry) && reg.size() == 3, at
      + "remove: a handle inside a block removes nothing");
  check(reg.remove(handle(0x1000), block, entry) && block.handle == a.handle && block.addr == a.addr && entry.bytes == 64
      && entry.kind == MemKind::vectors && entry.unit == 16 && reg.size() == 2,
      at + "remove: the handle of a block removes it and gives back handle, address and entry");
  check(reg.find(handle(0x1000), 1, start) == nullptr && reg.find(handle(0x1010), 1, start) == nullptr
      && !reg.remove(handle(0x1000), block, entry), at + "remove: a removed block is not found and not removed again");
  use = reg.use();
  check(use.vectors == 0 && use.matrices == 32 && use.work == 8, at + "the bytes of a removed block are not counted");
  check(reg.find(handle(0x1040), 8, start) != nullptr && start == 0x1040, at
      + "the neighbours of a removed block are still found");

  bool first = reg.pop(block);
  const void* one = block.handle;
  bool second = reg.pop(block);
  const void* two = block.handle;
  check(first && second && ((one == b.handle && two == c.handle) || (one == c.handle && two == b.handle)) && !reg.pop(block)
      && reg.size() == 0, at + "pop: gives every block once, then nothing");
}

//=========================================================
// BackendImpl on a runtime that records what it is asked
//=========================================================
// The runtime below has no memory and runs nothing: it hands out blocks
// that do not exist, notes every call as a line of text and checks what the
// comment at the top of fsils_dev_backend.h says a runtime may rely on.
// Its handles are not its addresses, so a back end that passes on a handle
// where an address belongs is seen. With it the logic of BackendImpl is run
// for sizes no machine of a test has, and for devices that fail.

// A device address of the recording runtime is its handle plus this.
const std::uintptr_t SPY_SHIFT = 0x1000000000000000ull;

// No scenario of this file needs more blocks in a reduction. The host side
// of a reduction is as long as its grid, so the runtime stops there.
const size_t SPY_MAX_REDUCE_BLOCKS = 2097152;

struct SpyBlock
{
  std::uintptr_t handle = 0;
  std::uintptr_t addr = 0;
  size_t bytes = 0;
  bool live = true;
  std::vector<unsigned char> data;  // the last small copy to its start
};

//--------
// SpyLog
//--------
// What the recording runtime was asked for, and how it is to behave.
//
struct SpyLog
{
  std::vector<std::string> calls;       // one line per call
  std::vector<SpyBlock> blocks;         // block k is "B<k>" in the lines
  std::vector<std::string> violations;  // calls a runtime need not expect
  std::vector<unsigned char> sent;      // the bytes of the last small upload
  std::vector<size_t> gridAsked;        // the arguments of reduce_grid
  bool ownGrid = false;                 // reduce_grid answers 5 blocks of 64 threads
  int failAlloc = 0;                    // the n-th call from now throws (0: none)
  int failFree = 0;
  int failFreeToo = 0;                  // a second release that fails, counted like the first
  int failUpload = 0;
  int failReduce = 0;
  std::uintptr_t next = 0x0070000000000000ull;

  static std::string text(const char* what)
  {
    return (what == nullptr) ? "(null)" : what;
  }

  // "B<k>+<offset>" for a device address with 'bytes' bytes behind it.
  std::string place(const void* p, const size_t bytes)
  {
    if (p == nullptr) {
      return "null";
    }
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    for (size_t k = 0; k < blocks.size(); k++) {
      const SpyBlock& b = blocks[k];
      if (b.live && a >= b.addr && a - b.addr <= b.bytes && bytes <= b.bytes - (a - b.addr)) {
        return "B" + num(k) + "+" + num(a - b.addr);
      }
    }
    violations.push_back("an address with " + num(bytes)
        + " bytes behind it that is not inside a live block of the runtime");
    return "?";
  }

  // The live block that holds these bytes at its start.
  std::string holding(const void* data, const size_t bytes) const
  {
    std::string found = "none";
    for (size_t k = 0; k < blocks.size(); k++) {
      const SpyBlock& b = blocks[k];
      if (b.live && b.data.size() == bytes && bytes > 0 && std::memcmp(b.data.data(), data, bytes) == 0) {
        found = (found == "none") ? "B" + num(k) : "several";
      }
    }
    return found;
  }

  template <class T>
  std::string holding(const std::vector<T>& v) const
  {
    return holding(v.data(), v.size() * sizeof(T));
  }

  // The block that was made last.
  std::string newest() const
  {
    return blocks.empty() ? "none" : "B" + num(blocks.size() - 1);
  }

  size_t live() const
  {
    size_t n = 0;
    for (const SpyBlock& b : blocks) {
      n += b.live ? 1 : 0;
    }
    return n;
  }

  // True if p is the handle of block 'label'.
  bool is_handle(const void* p, const std::string& label) const
  {
    for (size_t k = 0; k < blocks.size(); k++) {
      if ("B" + num(k) == label) {
        return blocks[k].handle == reinterpret_cast<std::uintptr_t>(p);
      }
    }
    return false;
  }

  template <class T>
  bool sent_is(const std::vector<T>& v) const
  {
    return sent.size() == v.size() * sizeof(T) && !v.empty() && std::memcmp(sent.data(), v.data(), sent.size()) == 0;
  }
};

SpyLog* spy = nullptr;

std::string spy_at(const void* p)
{
  return spy->place(p, 0);
}

std::string spy_real(const double v)
{
  char text[40];
  std::snprintf(text, sizeof(text), "%.17g", v);
  return text;
}

// The fields of a function object, as the back end has filled them in.
std::string spy_kernel(const fsils_dev::SpmvBsr4& f)
{
  return "SpmvBsr4 rp=" + spy_at(f.rp) + " cp=" + spy_at(f.cp) + " K=" + spy_at(f.K) + " U=" + spy_at(f.U)
      + " KU=" + spy_at(f.KU);
}

std::string spy_kernel(const fsils_dev::SpmvBsr3& f)
{
  return "SpmvBsr3 rp=" + spy_at(f.rp) + " cp=" + spy_at(f.cp) + " K=" + spy_at(f.K) + " U=" + spy_at(f.U)
      + " KU=" + spy_at(f.KU);
}

std::string spy_kernel(const fsils_dev::Axpy& f)
{
  return "Axpy a=" + spy_real(f.a) + " x=" + spy_at(f.x) + " y=" + spy_at(f.y);
}

std::string spy_kernel(const fsils_dev::Scal& f)
{
  return "Scal a=" + spy_real(f.a) + " x=" + spy_at(f.x);
}

std::string spy_kernel(const fsils_dev::Div& f)
{
  return "Div a=" + spy_real(f.a) + " x=" + spy_at(f.x);
}

std::string spy_kernel(const fsils_dev::Copy& f)
{
  return "Copy x=" + spy_at(f.x) + " y=" + spy_at(f.y);
}

std::string spy_kernel(const fsils_dev::SubRev& f)
{
  return "SubRev r=" + spy_at(f.r) + " u=" + spy_at(f.u);
}

std::string spy_kernel(const fsils_dev::Maxpy& f)
{
  return "Maxpy U=" + spy_at(f.U) + " coef=" + spy_at(f.coef) + " w=" + spy_at(f.w) + " len=" + num(f.len)
      + " count=" + num(f.count);
}

std::string spy_kernel(const fsils_dev::Dot& f)
{
  return "Dot u=" + spy_at(f.u) + " v=" + spy_at(f.v) + " n=" + num(f.n);
}

std::string spy_kernel(const fsils_dev::Mdot& f)
{
  return "Mdot U=" + spy_at(f.U) + " w=" + spy_at(f.w) + " len=" + num(f.len) + " n=" + num(f.n);
}

std::string spy_kernel(const fsils_dev::BcGather& f)
{
  return "BcGather off=" + spy_at(f.off) + " node=" + spy_at(f.node) + " val=" + spy_at(f.val) + " X="
      + spy_at(f.X) + " ncomp=" + num(f.ncomp) + " dof=" + num(f.dof);
}

std::string spy_kernel(const fsils_dev::BcScatter& f)
{
  return "BcScatter face=" + spy_at(f.face) + " node=" + spy_at(f.node) + " val=" + spy_at(f.val) + " coef="
      + spy_at(f.coef) + " S=" + spy_at(f.S) + " Y=" + spy_at(f.Y) + " ncomp=" + num(f.ncomp) + " dof=" + num(f.dof);
}

std::string spy_kernel(const fsils_dev::HaloPack& f)
{
  return "HaloPack idx=" + spy_at(f.idx) + " X=" + spy_at(f.X) + " buf=" + spy_at(f.buf) + " dof=" + num(f.dof);
}

std::string spy_kernel(const fsils_dev::HaloUnpackAdd& f)
{
  return "HaloUnpackAdd node=" + spy_at(f.node) + " off=" + spy_at(f.off) + " pos=" + spy_at(f.pos)
      + " buf=" + spy_at(f.buf) + " X=" + spy_at(f.X) + " dof=" + num(f.dof);
}

//------------
// SpyRuntime
//------------
//
class SpyRuntime
{
  public:
    explicit SpyRuntime(const Options&)
    {
    }

    const char* name() const
    {
      return "spy";
    }

    std::string describe() const
    {
      return "recording runtime of the test";
    }

    std::string device() const
    {
      return "the device of the recording runtime";
    }

    fsils_dev::DevBlock alloc(const size_t bytes, const char* what)
    {
      SpyLog& log = *spy;
      if (bytes == 0) {
        log.violations.push_back(SpyLog::text(what) + ": an allocation of 0 bytes");
      }
      if (log.failAlloc > 0 && --log.failAlloc == 0) {
        log.calls.push_back("alloc " + SpyLog::text(what) + " " + num(bytes) + " fails");
        throw std::runtime_error("[fsils_dev spy] " + SpyLog::text(what) + ": the test lets this allocation fail");
      }
      SpyBlock b;
      b.handle = log.next;
      b.addr = b.handle + SPY_SHIFT;
      b.bytes = bytes;
      log.next += (bytes / 4096 + 2) * 4096;
      log.blocks.push_back(b);
      log.calls.push_back("alloc " + SpyLog::text(what) + " " + num(bytes) + " = " + log.newest());
      fsils_dev::DevBlock block;
      block.handle = reinterpret_cast<void*>(b.handle);
      block.addr = reinterpret_cast<void*>(b.addr);
      return block;
    }

    void free(const fsils_dev::DevBlock& block, const char* what)
    {
      SpyLog& log = *spy;
      std::string label = "?";
      for (size_t k = 0; k < log.blocks.size(); k++) {
        SpyBlock& b = log.blocks[k];
        if (b.live && b.handle == reinterpret_cast<std::uintptr_t>(block.handle)
            && b.addr == reinterpret_cast<std::uintptr_t>(block.addr)) {
          b.live = false;
          label = "B" + num(k);
        }
      }
      if (label == "?") {
        log.violations.push_back(SpyLog::text(what) + ": the release of something that is not a live block of the runtime");
      }
      log.calls.push_back("free " + SpyLog::text(what) + " " + label);
      const bool first = log.failFree > 0 && --log.failFree == 0;
      const bool second = log.failFreeToo > 0 && --log.failFreeToo == 0;
      if (first || second) {
        throw std::runtime_error("[fsils_dev spy] " + SpyLog::text(what)
            + ": the test lets the release of " + label + " fail");
      }
    }

    void upload(void* dev, const void* host, const size_t bytes, const char* what)
    {
      SpyLog& log = *spy;
      const std::string where = log.place(dev, bytes);
      log.calls.push_back("upload " + SpyLog::text(what) + " " + where + " " + num(bytes));
      if (host == nullptr || bytes == 0) {
        log.violations.push_back(SpyLog::text(what) + ": a copy to the device of no bytes or from a null array");
        return;
      }
      if (log.failUpload > 0 && --log.failUpload == 0) {
        throw std::runtime_error("[fsils_dev spy] " + SpyLog::text(what) + ": the test lets this copy to the device fail");
      }
      log.sent.clear();
      if (bytes <= 4096) {
        const unsigned char* from = static_cast<const unsigned char*>(host);
        log.sent.assign(from, from + bytes);
        for (SpyBlock& b : log.blocks) {
          if (b.live && b.addr == reinterpret_cast<std::uintptr_t>(dev)) {
            b.data = log.sent;
          }
        }
      }
    }

    // The values of a device that has computed nothing: value k of a block
    // is k + 1.
    void download(void* host, const void* dev, const size_t bytes, const char* what)
    {
      SpyLog& log = *spy;
      const std::string where = log.place(dev, bytes);
      log.calls.push_back("download " + SpyLog::text(what) + " " + where + " " + num(bytes));
      if (host == nullptr || bytes == 0 || where == "?" || bytes % sizeof(double) != 0) {
        log.violations.push_back(SpyLog::text(what) + ": a copy to the host that is not a number of values of a block");
        return;
      }
      const size_t first = static_cast<size_t>(std::stoull(where.substr(where.find('+') + 1))) / sizeof(double);
      double* out = static_cast<double*>(host);
      for (size_t i = 0; i < bytes / sizeof(double); i++) {
        out[i] = static_cast<double>(first + i + 1);
      }
    }

    void zero(void* dev, const size_t bytes, const char* what)
    {
      SpyLog& log = *spy;
      log.calls.push_back("zero " + SpyLog::text(what) + " " + log.place(dev, bytes) + " " + num(bytes));
    }

    template <class F>
    void parallel_for(const size_t blocks, const size_t n, const F& f, const char* what)
    {
      SpyLog& log = *spy;
      // Blocks of 256 threads that cover the n entries, and not one more.
      if (blocks < 1 || blocks > GRID_MAX_BLOCKS || (blocks - 1) * GRID_THREADS >= n || blocks * GRID_THREADS < n) {
        log.violations.push_back(SpyLog::text(what) + ": a launch of " + num(blocks) + " blocks for " + num(n) + " entries");
      }
      log.calls.push_back("launch " + SpyLog::text(what) + " blocks=" + num(blocks) + " n=" + num(n) + " " + spy_kernel(f));
    }

    // The grid of a device, from the numbers of this file.
    fsils_dev::ReduceGrid reduce_grid(const size_t segLen) const
    {
      spy->gridAsked.push_back(segLen);
      if (spy->ownGrid) {
        return fsils_dev::ReduceGrid{5, 64};
      }
      size_t segBlocks = (segLen + GRID_BLOCK_TERMS - 1) / GRID_BLOCK_TERMS;
      segBlocks = std::min(std::max(segBlocks, static_cast<size_t>(1)), GRID_MAX_SEG_BLOCKS);
      return fsils_dev::ReduceGrid{segBlocks, GRID_THREADS};
    }

    template <class F>
    void reduce(const size_t blocks, const fsils_dev::ReduceGrid& grid, const F& f, double* partial, const char* what)
    {
      SpyLog& log = *spy;
      if (blocks < 1 || blocks > SPY_MAX_REDUCE_BLOCKS) {
        log.violations.push_back(SpyLog::text(what) + ": a reduction over " + num(blocks) + " blocks");
        throw std::logic_error("the recording runtime of the test was asked for a reduction over "
            + num(blocks) + " blocks");
      }
      const std::string where = log.place(partial, blocks * sizeof(double));
      log.calls.push_back("reduce " + SpyLog::text(what) + " blocks=" + num(blocks) + " grid=" + num(grid.segBlocks) + "x"
          + num(grid.threads) + " partial=" + where + " " + spy_kernel(f));
      if (log.failReduce > 0 && --log.failReduce == 0) {
        throw std::runtime_error("[fsils_dev spy] " + SpyLog::text(what) + ": the test lets this reduction fail");
      }
    }

    void sync(const char* what)
    {
      spy->calls.push_back("sync " + SpyLog::text(what));
    }
};

//-----
// Spy
//-----
// A back end on the recording runtime, and its log.
//
struct Spy
{
  SpyLog log;
  std::unique_ptr<Backend> be;
  size_t seen = 0;

  explicit Spy(const bool sync = false)
  {
    spy = &log;
    Options options;
    options.sync = sync;
    be.reset(new fsils_dev::BackendImpl<SpyRuntime>(options));
  }

  Spy(const Spy&) = delete;
  Spy& operator=(const Spy&) = delete;

  ~Spy()
  {
    be.reset();
    spy = nullptr;
  }

  // The calls of the runtime since the last look.
  std::vector<std::string> calls()
  {
    const std::vector<std::string> lines(log.calls.begin() + static_cast<std::ptrdiff_t>(seen), log.calls.end());
    seen = log.calls.size();
    return lines;
  }

  // Records the check that since the last look the runtime was called with
  // exactly 'expected': in this order, or in any order where the order is
  // the business of the back end.
  bool did(const std::string& name, std::vector<std::string> expected, const bool anyOrder = false)
  {
    std::vector<std::string> got = calls();
    std::string all;
    for (const std::string& line : got) {
      all += (all.empty() ? "" : "; ") + line;
    }
    if (anyOrder) {
      std::sort(got.begin(), got.end());
      std::sort(expected.begin(), expected.end());
    }
    std::string detail;
    if (got != expected) {
      size_t k = 0;
      while (k < got.size() && k < expected.size() && got[k] == expected[k]) {
        k++;
      }
      detail = "the runtime was called with: " + (all.empty() ? std::string("nothing") : all) + ". Expected "
          + (k < expected.size() ? "'" + expected[k] + "'" : std::string("nothing")) + " where it has "
          + (k < got.size() ? "'" + got[k] + "'" : std::string("nothing"));
    }
    return check(got == expected, "recording runtime: " + name, detail);
  }

  // Records the check that the back end has kept the contract of a runtime.
  bool clean(const std::string& name)
  {
    return check(log.violations.empty(), "recording runtime: " + name + ": every call was one a runtime has to expect",
        log.violations.empty() ? "" : num(log.violations.size()) + " were not, the first: " + log.violations[0]);
  }
};

bool spy_fails(const std::string& name, const std::string& operation, const std::function<void()>& fn)
{
  return check_throws(fn, "[fsils_dev spy] " + operation + ": the test lets", "recording runtime: " + name);
}

//----------------
// test_spy_calls
//----------------
// What the back end asks a runtime for, operation by operation, on a matrix
// of 5 nodes with 3 unknowns, 4 of them owned.
//
void test_spy_calls()
{
  Spy s;
  Backend* be = s.be.get();
  SpyLog& log = s.log;
  check(std::string(be->name()) == "spy" && be->describe().find("recording runtime of the test") != std::string::npos,
      "recording runtime: name() and describe() are those of the runtime", be->describe());
  check(be->device() == "the device of the recording runtime", "recording runtime: device() is that of the runtime", be->device());

  const std::vector<int> rowPtr = {0, 1, 2, 2, 3, 2, 3, 4, 5, 6};  // row 2 is empty
  const std::vector<int> colPtr = {0, 2, 1, 4, 3, 3, 0};
  std::vector<double> val(63);
  for (size_t k = 0; k < val.size(); k++) {
    val[k] = 0.5 + static_cast<double>(k);
  }
  Matrix* A = be->matrix_create(3, 5, 4, 7, rowPtr.data(), colPtr.data());
  const std::string R = log.holding(rowPtr);
  const std::string C = log.holding(colPtr);
  const std::string K = log.newest();
  s.did("matrix_create asks for arrays of the sizes of rowPtr, colPtr and Val and copies the two lists",
      {"alloc matrix_create 40 = " + R, "upload matrix_create " + R + "+0 40", "alloc matrix_create 28 = " + C,
          "upload matrix_create " + C + "+0 28", "alloc matrix_create 504 = " + K}, true);
  be->matrix_set_values(A, val.data());
  s.did("matrix_set_values is one copy of dof*dof*nnz values", {"upload matrix_set_values " + K + "+0 504"});
  check(log.holding(val) == K, "recording runtime: matrix_set_values copies the values of the caller");

  double* g = be->vec_create(A, 4);
  const std::string G = log.newest();
  double* w = be->vec_create(A, 3);
  const std::string W = log.newest();
  s.did("vec_create asks for count*dof*nNo values", {"alloc vec_create 480 = " + G, "alloc vec_create 360 = " + W});
  check(log.is_handle(g, G) && log.is_handle(w, W),
      "recording runtime: vec_create returns the handle of the runtime, not its address");
  const size_t len = 15;

  // Sizes that do not fit. "The text starts with "[fsils_dev" and names
  // the back end and the operation".
  refused("spy", "vec_create", "does not fit",
      "recording runtime: vec_create: the error for 2^64-1 vectors, whose values 64 bits "
      "cannot count, names the back end and the operation",
      [&]() { be->vec_create(A, std::numeric_limits<size_t>::max()); });
  check_throws([&]() { be->vec_create(A, static_cast<size_t>(1) << 59); }, "[fsils_dev|vec_create|does not fit",
      "recording runtime: vec_create: 2^59 vectors of 15 values, whose bytes 64 bits cannot count, are refused");
  s.did("vec_create asks the runtime for nothing when the size does not fit", {});

  // Vectors: the runtime gets the address behind the handle.
  be->vec_zero(A, g + 2 * len);
  s.did("vec_zero clears the 15 values of the third vector", {"zero vec_zero " + G + "+240 120"});
  std::vector<double> h(len);
  for (size_t t = 0; t < len; t++) {
    h[t] = 100.0 + static_cast<double>(t);
  }
  be->vec_upload(A, g + len, h.data());
  s.did("vec_upload copies 15 values to the second vector", {"upload vec_upload " + G + "+120 120"});
  check(log.sent_is(h), "recording runtime: vec_upload copies the values of the caller");
  be->vec_download(A, h.data(), w + 2 * len);
  s.did("vec_download copies the 15 values of the third vector", {"download vec_download " + W + "+240 120"});
  check(h[0] == 31.0 && h[14] == 45.0, "recording runtime: vec_download hands the values of the runtime to the caller");

  // Element-wise launches: one block of threads for 15 values or 5 rows.
  be->spmv(A, g, w);
  s.did("spmv launches SpmvBsr3 over the 5 rows with the arrays of the matrix",
      {"launch spmv blocks=1 n=5 SpmvBsr3 rp=" + R + "+0 cp=" + C + "+0 K=" + K + "+0 U=" + G + "+0 KU=" + W + "+0"});
  be->axpy(A, 1.5, g + len, w + len);
  s.did("axpy launches Axpy over the 15 values", {"launch axpy blocks=1 n=15 Axpy a=1.5 x=" + G + "+120 y=" + W + "+120"});
  be->scal(A, 2.5, w + len);
  s.did("scal launches Scal", {"launch scal blocks=1 n=15 Scal a=2.5 x=" + W + "+120"});
  be->div(A, 0.25, g + 3 * len);
  s.did("div launches Div", {"launch div blocks=1 n=15 Div a=0.25 x=" + G + "+360"});
  be->copy(A, g + len, w);
  s.did("copy launches Copy", {"launch copy blocks=1 n=15 Copy x=" + G + "+120 y=" + W + "+0"});
  be->sub_rev(A, w + 2 * len, g);
  s.did("sub_rev launches SubRev", {"launch sub_rev blocks=1 n=15 SubRev r=" + W + "+240 u=" + G + "+0"});
  const std::vector<double> coef = {0.5, -0.25, 2.0};
  be->maxpy(A, g + len, 3, coef.data(), w);
  const std::string Cf = log.newest();
  s.did("maxpy makes a buffer for its 3 coefficients, copies them and launches Maxpy",
      {"alloc maxpy 24 = " + Cf, "upload maxpy " + Cf + "+0 24",
          "launch maxpy blocks=1 n=15 Maxpy U=" + G + "+120 coef=" + Cf + "+0 w=" + W + "+0 len=15 count=3"});
  check(log.sent_is(coef), "recording runtime: maxpy copies the coefficients of the caller");
  be->maxpy(A, g, 2, coef.data(), w);
  s.did("maxpy with fewer vectors uses the buffer it has",
      {"upload maxpy " + Cf + "+0 16", "launch maxpy blocks=1 n=15 Maxpy U=" + G + "+0 coef=" + Cf + "+0 w=" + W
      + "+0 len=15 count=2"});

  // Reductions: the grid is the one the runtime chooses for the 12 owned
  // values, one partial sum per block comes back in one copy.
  double r = be->dot(A, g + len, w + 2 * len);
  const std::string P1 = log.newest();
  s.did("dot asks for one partial sum, launches Dot over the 12 owned values and copies the partial sum back",
      {"alloc dot 8 = " + P1, "reduce dot blocks=1 grid=1x256 partial=" + P1 + "+0 Dot u=" + G + "+120 v=" + W + "+240 n=12",
          "download dot " + P1 + "+0 8"});
  check(r == 1.0 && log.gridAsked.size() == 1 && log.gridAsked[0] == 12,
      "recording runtime: dot asks the runtime for the grid of 12 terms and returns the partial sum of its one block");
  double out[4] = {77.0, 77.0, 77.0, 77.0};
  be->mdot(A, g, 3, w, out);
  const std::string P3 = log.newest();
  s.did("mdot with 3 vectors releases the buffer of one partial sum, asks for one of three and launches Mdot",
      {"free mdot " + P1, "alloc mdot 24 = " + P3,
          "reduce mdot blocks=3 grid=1x256 partial=" + P3 + "+0 Mdot U=" + G + "+0 w=" + W + "+0 len=15 n=12",
          "download mdot " + P3 + "+0 24"});
  check(out[0] == 1.0 && out[1] == 2.0 && out[2] == 3.0 && out[3] == 77.0,
      "recording runtime: mdot returns the partial sum of the block of each vector and writes no fourth value");

  // The grid is the business of the runtime: with 5 blocks of 64 threads
  // per segment the back end launches 5 blocks per segment and adds their
  // partial sums.
  log.ownGrid = true;
  r = be->dot(A, g, w);
  const std::string P6 = log.newest();
  s.did("dot on a runtime with 5 blocks per segment: a buffer of twice the old size, 5 blocks, 5 partial sums copied back",
      {"free dot " + P3, "alloc dot 48 = " + P6, "reduce dot blocks=5 grid=5x64 partial=" + P6 + "+0 Dot u=" + G
      + "+0 v=" + W + "+0 n=12",
          "download dot " + P6 + "+0 40"});
  check(r == 15.0, "recording runtime: dot adds the partial sums of the 5 blocks of its segment", spy_real(r));
  be->mdot(A, g, 2, w, out);
  const std::string P12 = log.newest();
  s.did("mdot with 2 vectors on that runtime: a buffer of twice the old size, 10 blocks",
      {"free mdot " + P6, "alloc mdot 96 = " + P12,
          "reduce mdot blocks=10 grid=5x64 partial=" + P12 + "+0 Mdot U=" + G + "+0 w=" + W + "+0 len=15 n=12",
          "download mdot " + P12 + "+0 80"});
  check(out[0] == 15.0 && out[1] == 40.0 && out[2] == 3.0,
      "recording runtime: mdot adds the partial sums of the blocks 0..4 for the first vector and 5..9 for the second");

  // Halo: 3 buffer positions for 2 nodes.
  const std::vector<int> packNode = {1, 3, 1};
  const std::vector<int> haloNode = {3, 1};
  const std::vector<int> haloOff = {0, 1, 3};
  const std::vector<int> haloPos = {1, 0, 2};
  be->matrix_set_halo(A, 3, packNode.data(), 2, haloNode.data(), haloOff.data(), haloPos.data());
  const std::string PN = log.holding(packNode);
  const std::string HN = log.holding(haloNode);
  const std::string HO = log.holding(haloOff);
  const std::string HP = log.holding(haloPos);
  const std::string HB = log.newest();
  s.did("matrix_set_halo copies its four lists and asks for a buffer of dof*nPack values",
      {"alloc matrix_set_halo 12 = " + PN, "upload matrix_set_halo " + PN + "+0 12", "alloc matrix_set_halo 8 = " + HN,
          "upload matrix_set_halo " + HN + "+0 8", "alloc matrix_set_halo 12 = " + HO,
          "upload matrix_set_halo " + HO + "+0 12", "alloc matrix_set_halo 12 = " + HP, "upload matrix_set_halo " + HP
          + "+0 12", "alloc matrix_set_halo 72 = " + HB}, true);
  std::vector<double> buf(10, 77.0);
  be->halo_pack(A, g + len, buf.data());
  s.did("halo_pack launches HaloPack over the 3 positions and copies the buffer back",
      {"launch halo_pack blocks=1 n=3 HaloPack idx=" + PN + "+0 X=" + G + "+120 buf=" + HB + "+0 dof=3",
      "download halo_pack " + HB + "+0 72"});
  check(buf[0] == 1.0 && buf[8] == 9.0 && buf[9] == 77.0,
      "recording runtime: halo_pack hands dof*nPack values to the caller, not one more");
  buf.resize(9);
  be->halo_unpack_add(A, buf.data(), w + len);
  s.did("halo_unpack_add copies the buffer to the device, then launches HaloUnpackAdd over the 2 halo nodes",
      {"upload halo_unpack_add " + HB + "+0 72",
          "launch halo_unpack_add blocks=1 n=2 HaloUnpackAdd node=" + HN + "+0 off=" + HO + "+0 pos=" + HP
          + "+0 buf=" + HB + "+0 X=" + W
              + "+120 dof=3"});
  check(log.sent_is(buf), "recording runtime: halo_unpack_add copies the values of the caller");

  // Faces: 2 faces with 2 components; 3 gather and 3 scatter entries.
  const std::vector<int> gOff = {0, 2, 3};
  const std::vector<int> gNode = {4, 4, 0};
  const std::vector<int> sOff = {0, 1, 3};
  const std::vector<int> sNode = {2, 3, 4};
  const std::vector<double> gVal = {0.5, 0.25, -0.5, 1.5, 2.0, 0.125};
  const std::vector<double> sVal = {0.75, -0.25, 1.25, 0.5, -1.0, 3.0};
  const std::vector<int> faceOfEntry = {0, 1, 1};
  be->matrix_set_faces(A, 2, 2, gOff.data(), gNode.data(), gVal.data(), sOff.data(), sNode.data(), sVal.data());
  const std::string GO = log.holding(gOff);
  const std::string GN = log.holding(gNode);
  const std::string GV = log.holding(gVal);
  const std::string SN = log.holding(sNode);
  const std::string SV = log.holding(sVal);
  const std::string SF = log.holding(faceOfEntry);
  const std::string FC = log.newest();
  s.did("matrix_set_faces copies its lists and the face of every scatter entry (0, 1, 1) and asks for room for 2*nFaces values",
      {"alloc matrix_set_faces 12 = " + GO, "upload matrix_set_faces " + GO + "+0 12", "alloc matrix_set_faces 12 = " + GN,
          "upload matrix_set_faces " + GN + "+0 12", "alloc matrix_set_faces 48 = " + GV,
          "upload matrix_set_faces " + GV + "+0 48", "alloc matrix_set_faces 12 = " + SN, "upload matrix_set_faces " + SN
          + "+0 12", "alloc matrix_set_faces 48 = " + SV, "upload matrix_set_faces " + SV + "+0 48",
          "alloc matrix_set_faces 12 = " + SF, "upload matrix_set_faces " + SF + "+0 12",
          "alloc matrix_set_faces 32 = " + FC}, true);
  log.gridAsked.clear();
  double S[3] = {77.0, 77.0, 77.0};
  be->bc_gather(A, g + len, S);
  s.did("bc_gather launches BcGather with one segment per face on the grid of the runtime",
      {"reduce bc_gather blocks=10 grid=5x64 partial=" + P12 + "+0 BcGather off=" + GO + "+0 node=" + GN
      + "+0 val=" + GV + "+0 X=" + G
              + "+120 ncomp=2 dof=3", "download bc_gather " + P12 + "+0 80"});
  check(S[0] == 15.0 && S[1] == 40.0 && S[2] == 77.0 && log.gridAsked.size() == 1 && log.gridAsked[0] == 2,
      "recording runtime: bc_gather asks for the grid of the longest gather list (2 entries) and returns one sum per face");
  const std::vector<double> staged = {0.2, -0.4, 0.3, 0.6};  // the coefficients of the faces, then their sums
  be->bc_scatter(A, staged.data(), staged.data() + 2, w + 2 * len);
  s.did("bc_scatter copies coefficients and sums in one copy, then launches BcScatter over the 3 scatter entries",
      {"upload bc_scatter " + FC + "+0 32",
          "launch bc_scatter blocks=1 n=3 BcScatter face=" + SF + "+0 node=" + SN + "+0 val=" + SV
          + "+0 coef=" + FC + "+0 S=" + FC
              + "+16 Y=" + W + "+240 ncomp=2 dof=3"});
  check(log.sent_is(staged), "recording runtime: bc_scatter sends the coefficients of the faces, then their sums");

  // Faces again, more of them: the lists of the matrix are replaced by
  // lists of exactly the new size, the staging buffer (work memory) by one
  // of twice its size at least. What is replaced is released first.
  const std::vector<int> gOff3 = {0, 2, 3, 5};
  const std::vector<int> gNode3 = {4, 4, 0, 1, 2};
  const std::vector<int> sOff3 = {0, 1, 3, 4};
  const std::vector<int> sNode3 = {2, 3, 4, 0};
  const std::vector<double> gVal3 = {0.5, 0.25, -0.5, 1.5, 2.0, 0.125, 3.5, 4.5, 5.5, 6.5};
  const std::vector<double> sVal3 = {0.75, -0.25, 1.25, 0.5, -1.0, 3.0, 7.5, 8.5};
  const std::vector<int> faceOfEntry3 = {0, 1, 1, 2};
  be->matrix_set_faces(A, 3, 2, gOff3.data(), gNode3.data(), gVal3.data(), sOff3.data(), sNode3.data(), sVal3.data());
  {
    const std::vector<std::string> lines = s.calls();
    auto position = [&](const std::string& line) {
      return static_cast<size_t>(std::find(lines.begin(), lines.end(), line) - lines.begin());
    };
    const std::string GN3 = log.holding(gNode3);
    const std::string FC3 = log.newest();
    const size_t none = lines.size();
    check(position("free matrix_set_faces " + GN) < position("alloc matrix_set_faces 20 = " + GN3)
        && position("alloc matrix_set_faces 20 = " + GN3) < none,
        "recording runtime: a list of the matrix that has to grow is released, then made with exactly the new size");
    check(position("free matrix_set_faces " + FC) < position("alloc matrix_set_faces 64 = " + FC3)
        && position("alloc matrix_set_faces 64 = " + FC3) < none,
        "recording runtime: the staging buffer of the faces is released, then made with twice its size (8 values for 3 faces)");
    check(log.holding(faceOfEntry3) != "none" && log.holding(sNode3) != "none" && log.holding(gVal3) != "none"
        && log.holding(sVal3) != "none" && log.holding(gOff3) != "none" && lines.size() == 20,
        "recording runtime: every list of the new faces was copied: 7 releases, 7 allocations and 6 copies",
        num(lines.size()) + " calls");
  }
  s.clean("the operations of one matrix");

  // The end: a matrix gives back its 15 arrays, the back end the rest.
  const size_t before = log.live();
  be->matrix_destroy(A);
  {
    const std::vector<std::string> lines = s.calls();
    size_t frees = 0;
    for (const std::string& line : lines) {
      frees += (line.compare(0, 20, "free matrix_destroy ") == 0) ? 1 : 0;
    }
    check(frees == 15 && lines.size() == 15 && log.live() == before - 15,
        "recording runtime: matrix_destroy releases the 15 arrays of the matrix and nothing else",
        num(frees) + " releases in " + num(lines.size()) + " calls");
  }
  be->shutdown();
  s.did("shutdown releases the two blocks of vectors and the two buffers of the back end",
      {"free shutdown " + G, "free shutdown " + W, "free shutdown " + Cf, "free shutdown " + P12}, true);
  check(log.live() == 0, "recording runtime: after shutdown no block of the runtime is left");
  s.be.reset();
  s.did("the destructor of a back end that was shut down releases nothing", {});
  s.clean("the end of a back end");
}

//---------------
// test_spy_sync
//---------------
// Options::sync: "Wait for the device after every launch."
//
void test_spy_sync()
{
  Spy s(true);
  Backend* be = s.be.get();
  SpyLog& log = s.log;
  const std::vector<int> rowPtr = {0, 0, 1, 1};
  const std::vector<int> colPtr = {1, 0};
  const std::vector<double> val(18, 0.5);
  Matrix* A = be->matrix_create(3, 2, 2, 2, rowPtr.data(), colPtr.data());
  be->matrix_set_values(A, val.data());
  double* v = be->vec_create(A, 3);
  s.calls();
  const std::string V = log.newest();
  check(be->counters().syncs == 0, "recording runtime, Options::sync: copies and allocations are not waited for");

  be->vec_zero(A, v);
  s.did("Options::sync: vec_zero waits after its fill", {"zero vec_zero " + V + "+0 48", "sync vec_zero"});
  be->axpy(A, 2.0, v, v + 6);
  s.did("Options::sync: axpy waits after its launch",
      {"launch axpy blocks=1 n=6 Axpy a=2 x=" + V + "+0 y=" + V + "+48", "sync axpy"});
  be->spmv(A, v, v + 12);
  {
    const std::vector<std::string> lines = s.calls();
    check(lines.size() == 2 && lines[0].compare(0, 12, "launch spmv ") == 0 && lines[1] == "sync spmv",
        "recording runtime: Options::sync: spmv waits after its launch");
  }
  const double coef[2] = {1.0, 2.0};
  be->maxpy(A, v, 2, coef, v + 12);
  {
    const std::vector<std::string> lines = s.calls();
    check(lines.size() == 4 && lines[2].compare(0, 13, "launch maxpy ") == 0 && lines[3] == "sync maxpy",
        "recording runtime: Options::sync: maxpy waits after its launch");
  }
  be->dot(A, v, v + 6);
  const std::string P = log.newest();
  s.did("Options::sync: dot waits after its launch, before it copies the partial sums",
      {"alloc dot 8 = " + P, "reduce dot blocks=1 grid=1x256 partial=" + P + "+0 Dot u=" + V + "+0 v=" + V
      + "+48 n=6", "sync dot",
          "download dot " + P + "+0 8"});
  be->sync();
  s.did("Options::sync: sync() is one wait", {"sync sync"});
  const Counters c = be->counters();
  check(c.launches == 5 && c.syncs == 6, "recording runtime: Options::sync: 5 launches and 6 waits were counted",
      num(c.launches) + " and " + num(c.syncs));
  s.be.reset();
  s.did("the destructor of a back end that was not shut down releases its 6 blocks",
      {"free the end of the back end B0", "free the end of the back end B1", "free the end of the back end B2",
          "free the end of the back end B3", "free the end of the back end B4", "free the end of the back end B5"}, true);
  s.clean("Options::sync");
}

//-------------------
// test_spy_no_nodes
//-------------------
// A process without nodes: "bytes > 0" is all a runtime has to allocate,
// and nothing is launched over nothing.
//
void test_spy_no_nodes()
{
  for (int dof = 3; dof <= 4; dof++) {
    Spy s;
    Backend* be = s.be.get();
    SpyLog& log = s.log;
    const std::string d = "no nodes, dof " + num(dof) + ": ";
    Matrix* A = be->matrix_create(dof, 0, 0, 0, nullptr, nullptr);
    be->matrix_set_values(A, nullptr);
    be->matrix_set_halo(A, 0, nullptr, 0, nullptr, nullptr, nullptr);
    be->matrix_set_faces(A, 0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    s.did(d + "a matrix without nodes asks the runtime for nothing", {});
    double* v = be->vec_create(A, 2);
    const std::string V = log.newest();
    s.did(d + "its vectors are one block of one value", {"alloc vec_create 8 = " + V});
    const MemoryUse m = be->memory_use();
    check(m.vectors == 8 && m.matrices == 0 && m.work == 0, "recording runtime: " + d + "memory_use counts the 8 bytes");
    double out[3] = {77.0, 77.0, 77.0};
    double host[4] = {0.5, 0.5, 0.5, 0.5};
    be->vec_zero(A, v);
    be->vec_upload(A, v, nullptr);
    be->vec_download(A, nullptr, v);
    be->spmv(A, v, v);
    be->axpy(A, 2.0, v, v);
    be->scal(A, 2.0, v);
    be->div(A, 2.0, v);
    be->copy(A, v, v);
    be->sub_rev(A, v, v);
    be->maxpy(A, v, 2, host, v);
    be->halo_pack(A, v, nullptr);
    be->halo_unpack_add(A, nullptr, v);
    be->bc_gather(A, v, nullptr);
    be->bc_scatter(A, nullptr, nullptr, v);
    const double r = be->dot(A, v, v);
    be->mdot(A, v, 3, v, out);
    s.did(d + "no operation on vectors without values calls the runtime", {});
    const Counters c = be->counters();
    check(r == 0.0 && out[0] == 0.0 && out[1] == 0.0 && out[2] == 0.0 && c.launches == 0
        && c.uploads == 0 && c.downloads == 0, "recording runtime: " + d + "dot and mdot are 0, and nothing was counted");
    // "It ... may be offset by whole vectors": with vectors of no values
    // the only handle of the block is the one vec_create returned.
    refused("spy", "vec_zero", "", "recording runtime: " + d
        + "a handle one value after the handle of the vectors is refused",
        [&]() { be->vec_zero(A, v + 1); });
    be->vec_destroy(v);
    be->matrix_destroy(A);
    s.did(d + "the block of the vectors is released, the matrix has nothing to release", {"free vec_destroy " + V});
    s.clean(d + "all operations");
  }
}

//------------------
// test_spy_failures
//------------------
// A device that fails: what the back end leaves behind.
//
void test_spy_failures()
{
  // 4 nodes with 3 unknowns, 3 of them owned; the rows 2 and 3 are empty.
  const std::vector<int> rowPtr = {0, 0, 1, 1, 2, 1, 2, 1};
  const std::vector<int> colPtr = {1, 0};
  const std::vector<double> val(18, 0.5);
  const std::vector<int> packNode = {1, 0, 1};
  const std::vector<int> haloNode = {0, 1};
  const std::vector<int> haloOff = {0, 1, 3};
  const std::vector<int> haloPos = {1, 0, 2};
  const std::vector<int> gOff = {0, 2};
  const std::vector<int> gNode = {1, 1};
  const std::vector<int> sOff = {0, 1};
  const std::vector<int> sNode = {0};
  const std::vector<double> gVal = {0.5, 0.25, -0.5, 1.5};
  const std::vector<double> sVal = {0.75, -0.25};
  auto create = [&](Backend* be) { return be->matrix_create(3, 4, 3, 2, rowPtr.data(), colPtr.data()); };
  auto halo = [&](Backend* be, Matrix* A) {
    be->matrix_set_halo(A, 3, packNode.data(), 2, haloNode.data(), haloOff.data(), haloPos.data());
  };
  auto faces = [&](Backend* be, Matrix* A) {
    be->matrix_set_faces(A, 1, 2, gOff.data(), gNode.data(), gVal.data(), sOff.data(), sNode.data(), sVal.data());
  };

  // matrix_create: whichever allocation or copy fails, nothing is left.
  for (int k = 1; k <= 5; k++) {
    Spy s;
    Backend* be = s.be.get();
    const bool allocation = k <= 3;
    const std::string which = allocation ? "allocation " + num(k) : "copy " + num(k - 3);
    (allocation ? s.log.failAlloc : s.log.failUpload) = allocation ? k : k - 3;
    spy_fails("matrix_create passes on the error when its " + which + " fails", "matrix_create", [&]() { create(be); });
    const MemoryUse m = be->memory_use();
    check(s.log.live() == 0 && m.matrices == 0,
        "recording runtime: matrix_create leaves no device memory behind when its " + which
        + " fails", num(s.log.live()) + " blocks, " + num(m.matrices) + " bytes");
    Matrix* A = nullptr;
    accepted("recording runtime: matrix_create works after its " + which + " failed", [&]() { A = create(be); });
    accepted("recording runtime: the matrix made after a failed " + which + " can be used and destroyed", [&]() {
      be->matrix_set_values(A, val.data());
      be->matrix_destroy(A);
    });
    check(s.log.live() == 0, "recording runtime: after a failed " + which
        + " and a matrix made and destroyed nothing is left");
    s.clean("matrix_create with a failing " + which);
  }

  // matrix_set_values: values that did not arrive are not values. A product
  // with them would be a product with whatever the device memory held.
  {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    double* v = be->vec_create(A, 2);
    s.log.failUpload = 1;
    spy_fails("matrix_set_values passes on the error when its copy fails", "matrix_set_values",
        [&]() { be->matrix_set_values(A, val.data()); });
    refused("spy", "spmv", "no values yet",
        "recording runtime: spmv is refused after the values of the matrix could not be sent",
        [&]() { be->spmv(A, v, v + 12); });
    accepted("recording runtime: matrix_set_values works after its copy failed, and spmv after it", [&]() {
      be->matrix_set_values(A, val.data());
      be->spmv(A, v, v + 12);
    });
    // The same for values that were to replace earlier ones: the copy may
    // have overwritten a part of them.
    s.log.failUpload = 1;
    spy_fails("matrix_set_values passes on the error when the copy of new values fails", "matrix_set_values",
        [&]() { be->matrix_set_values(A, val.data()); });
    refused("spy", "spmv", "no values yet",
        "recording runtime: spmv is refused after new values of a matrix that had values could not be sent",
        [&]() { be->spmv(A, v, v + 12); });
    accepted("recording runtime: matrix_set_values works after the copy of new values failed, and spmv after it", [&]() {
      be->matrix_set_values(A, val.data());
      be->spmv(A, v, v + 12);
    });
    accepted("recording runtime: shutdown after values that could not be sent", [&]() { be->shutdown(); });
    s.clean("matrix_set_values with a failing copy");
  }

  // matrix_destroy: "the first failure is thrown after everything was tried".
  {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    halo(be, A);
    s.calls();
    s.log.failFree = 2;
    s.log.failFreeToo = 4;
    std::string thrown;
    try {
      be->matrix_destroy(A);
    } catch (const std::runtime_error& e) {
      thrown = e.what();
    }
    const std::vector<std::string> lines = s.calls();
    const MemoryUse m = be->memory_use();
    check(lines.size() == 8 && s.log.live() == 0 && m.matrices == 0 && m.work == 0,
        "recording runtime: matrix_destroy releases the other 6 arrays of the matrix when the releases of two fail",
        num(lines.size()) + " releases, " + num(s.log.live()) + " blocks left");
    check(lines.size() == 8 && thrown == "[fsils_dev spy] matrix_destroy: the test lets the release of "
        + lines[1].substr(20) + " fail",
        "recording runtime: matrix_destroy throws the error of the first of two releases that fail", thrown);
    refused("spy", "vec_len", "matrix",
        "recording runtime: a matrix whose destruction met a failing release is destroyed all the same",
        [&]() { be->vec_len(A); });
    accepted("recording runtime: shutdown after a release failed in matrix_destroy", [&]() { be->shutdown(); });
    s.clean("matrix_destroy with a failing release");
  }

  // shutdown: "The back end is dead afterwards, whatever fails; the first
  // failure is thrown at the end."
  {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    double* v = be->vec_create(A, 2);
    be->dot(A, v, v);
    s.calls();
    s.log.failFree = 2;
    s.log.failFreeToo = 4;
    std::string thrown;
    try {
      be->shutdown();
    } catch (const std::runtime_error& e) {
      thrown = e.what();
    }
    const std::vector<std::string> lines = s.calls();
    const MemoryUse m = be->memory_use();
    check(lines.size() == 5 && s.log.live() == 0 && m.vectors == 0 && m.matrices == 0 && m.work == 0,
        "recording runtime: shutdown releases the other 3 blocks when the releases of two fail",
        num(lines.size()) + " releases, " + num(s.log.live()) + " blocks left");
    check(lines.size() == 5 && thrown == "[fsils_dev spy] shutdown: the test lets the release of "
        + lines[1].substr(14) + " fail",
        "recording runtime: shutdown throws the error of the first of two releases that fail", thrown);
    refused("spy", "vec_zero", "shut down", "recording runtime: the back end is shut down although a release failed",
        [&]() { be->vec_zero(A, v); });
    s.be.reset();
    s.did("the destructor after a shutdown that failed releases nothing again", {});
    s.clean("shutdown with a failing release");
  }

  // The destructor "does the same without throwing".
  {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    be->vec_create(A, 2);
    s.calls();
    s.log.failFree = 1;
    accepted("recording runtime: the destructor does not throw when a release fails", [&]() { s.be.reset(); });
    check(s.calls().size() == 4 && s.log.live() == 0,
        "recording runtime: the destructor releases the other 3 blocks when the release of one fails");
  }

  // A buffer that cannot grow: it was released first, and the back end
  // knows that it has none.
  {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    double* v = be->vec_create(A, 4);
    const double coef[3] = {1.0, 2.0, 3.0};
    be->maxpy(A, v, 1, coef, v + 36);
    be->dot(A, v, v);
    s.calls();
    s.log.failAlloc = 1;
    spy_fails("maxpy passes on the error when its buffer of coefficients cannot grow", "maxpy",
        [&]() { be->maxpy(A, v, 3, coef, v + 36); });
    MemoryUse m = be->memory_use();
    check(m.work == 8,
        "recording runtime: the buffer of coefficients that could not grow is gone, the partial sum is still there",
        num(m.work) + " bytes of work memory");
    s.calls();
    accepted("recording runtime: maxpy works again after its buffer could not grow",
        [&]() { be->maxpy(A, v, 1, coef, v + 36); });
    {
      const std::vector<std::string> lines = s.calls();
      check(lines.size() == 3 && lines[0].compare(0, 14, "alloc maxpy 8 ") == 0,
          "recording runtime: maxpy then makes a new buffer", lines.empty() ? "" : lines[0]);
    }
    s.log.failAlloc = 1;
    spy_fails("mdot passes on the error when its buffer of partial sums cannot grow", "mdot", [&]() {
      double out[3];
      be->mdot(A, v, 3, v + 36, out);
    });
    m = be->memory_use();
    check(m.work == 8, "recording runtime: the buffer of partial sums that could not grow is gone", num(m.work)
        + " bytes of work memory");
    double r = 0.0;
    accepted("recording runtime: dot works again after the buffer of partial sums could not grow",
        [&]() { r = be->dot(A, v, v); });
    check(r == 1.0, "recording runtime: and returns its partial sum");
    s.log.failReduce = 1;
    spy_fails("dot passes on the error of a reduction that fails", "dot", [&]() { be->dot(A, v, v); });
    accepted("recording runtime: dot works again after a reduction failed", [&]() { r = be->dot(A, v, v); });
    accepted("recording runtime: shutdown after buffers could not grow (nothing is released twice)",
        [&]() { be->shutdown(); });
    check(s.log.live() == 0, "recording runtime: nothing is left after that shutdown");
    s.clean("buffers that cannot grow");
  }

  // Lists that could not be sent are not used. The lists are sent, then
  // sent again with every one of them longer, so that every array of the
  // matrix has to grow: 5 allocations for the halo, 7 for the faces.
  for (int k = 1; k <= 7; k++) {
    Spy s;
    Backend* be = s.be.get();
    Matrix* A = create(be);
    double* v = be->vec_create(A, 2);
    halo(be, A);
    faces(be, A);
    double buf[15];
    if (k <= 5) {
      const std::vector<int> packNode2 = {1, 0, 1, 2, 0};
      const std::vector<int> haloNode2 = {0, 1, 2};
      const std::vector<int> haloOff2 = {0, 2, 4, 5};
      const std::vector<int> haloPos2 = {1, 4, 0, 2, 3};
      s.log.failAlloc = k;
      spy_fails("matrix_set_halo passes on the error when allocation " + num(k)
          + " of longer lists fails", "matrix_set_halo",
          [&]() { be->matrix_set_halo(A, 5, packNode2.data(), 3, haloNode2.data(), haloOff2.data(), haloPos2.data()); });
      s.calls();
      accepted("recording runtime: halo_pack and halo_unpack_add are accepted after matrix_set_halo failed", [&]() {
        be->halo_pack(A, v, buf);
        be->halo_unpack_add(A, buf, v);
      });
      s.did("after allocation " + num(k)
          + " of matrix_set_halo failed the half-sent lists are not used: nothing is launched", {});
      accepted("recording runtime: matrix_set_halo works after allocation " + num(k) + " failed", [&]() { halo(be, A); });
      s.calls();
      be->halo_pack(A, v, buf);
      check(s.calls().size() == 2, "recording runtime: and halo_pack then launches and copies again");
    }

    const std::vector<int> gOff2 = {0, 3, 4};
    const std::vector<int> gNode2 = {1, 1, 0, 2};
    const std::vector<int> sOff2 = {0, 2, 3};
    const std::vector<int> sNode2 = {0, 1, 2};
    const std::vector<double> gVal2 = {0.5, 0.25, -0.5, 1.5, 2.5, 3.5, 4.5, 5.5};
    const std::vector<double> sVal2 = {0.75, -0.25, 4.5, 5.5, 6.5, 7.5};
    s.log.failAlloc = k;
    spy_fails("matrix_set_faces passes on the error when allocation " + num(k) + " of longer lists fails",
        "matrix_set_faces", [&]() {
      be->matrix_set_faces(A, 2, 2, gOff2.data(), gNode2.data(), gVal2.data(), sOff2.data(), sNode2.data(), sVal2.data());
    });
    s.calls();
    double S[2] = {0.5, 0.5};
    accepted("recording runtime: bc_gather and bc_scatter are accepted after matrix_set_faces failed", [&]() {
      be->bc_gather(A, v, S);
      be->bc_scatter(A, S, S, v);
    });
    s.did("after allocation " + num(k)
        + " of matrix_set_faces failed the half-sent lists are not used: nothing is launched", {});
    accepted("recording runtime: matrix_set_faces works after allocation " + num(k) + " failed", [&]() { faces(be, A); });
    s.calls();
    be->bc_gather(A, v, S);
    check(s.calls().size() >= 2, "recording runtime: and bc_gather then launches and copies again");
    accepted("recording runtime: shutdown after lists could not be sent", [&]() { be->shutdown(); });
    check(s.log.live() == 0, "recording runtime: nothing is left after lists could not be sent (allocation " + num(k) + ")");
    s.clean("lists that cannot be sent, allocation " + num(k));
  }
}

#if defined(FSILS_DEV_TEST_POSIX)

//---------------
// test_spy_huge
//---------------
// A matrix of 2^29 + 3 nodes with 4 unknowns and 2^27 + 5 blocks: a vector
// has more than 2^31 values and 2^34 bytes. The structure is address space
// that reads as zero (every row is block 0, every block in column 0), the
// device is the recording runtime.
//
void test_spy_huge()
{
  const std::string name = "recording runtime, 2^29 + 3 nodes";
  const int nNo = 536870915;
  const int mynNo = 536870913;
  const int nnz = 134217733;
  Space<int> rowPtr(2 * static_cast<size_t>(nNo));
  Space<int> colPtr(static_cast<size_t>(nnz));
  Space<double> val(16 * static_cast<size_t>(nnz));
  if (!reserved(name, {rowPtr.get(), colPtr.get(), val.get()})) {
    return;
  }
  Spy s;
  Backend* be = s.be.get();
  SpyLog& log = s.log;
  Matrix* A = nullptr;
  if (!accepted(name + ": matrix_create accepts the structure",
      [&]() { A = be->matrix_create(4, nNo, mynNo, nnz, rowPtr.get(), colPtr.get()); })) {
    return;
  }
  const std::string K = log.newest();
  s.did("2^29 + 3 nodes: matrix_create asks for 2*nNo and nnz integers and 16*nnz values, in bytes beyond 2^32",
      {"alloc matrix_create 4294967320 = B0", "upload matrix_create B0+0 4294967320", "alloc matrix_create 536870932 = B1",
          "upload matrix_create B1+0 536870932", "alloc matrix_create 17179869824 = " + K}, true);
  be->matrix_set_values(A, val.get());
  s.did("2^29 + 3 nodes: matrix_set_values copies 16*nnz values", {"upload matrix_set_values " + K + "+0 17179869824"});
  MemoryUse m = be->memory_use();
  const size_t len = be->vec_len(A);
  check(len == 2147483660ull && m.matrices == 22011708076ull, name
      + ": a vector has 4*(2^29 + 3) values, the matrix 22011708076 bytes",
      num(len) + " values, " + num(m.matrices) + " bytes");

  double* v = be->vec_create(A, 3);
  const std::string V = log.newest();
  s.did("2^29 + 3 nodes: three vectors are 51539607840 bytes", {"alloc vec_create 51539607840 = " + V});
  be->vec_zero(A, v + 2 * len);
  s.did("2^29 + 3 nodes: vec_zero clears the third vector, 2^35 bytes into the block",
      {"zero vec_zero " + V + "+34359738560 17179869280"});
  be->axpy(A, 1.5, v, v + 2 * len);
  s.did("2^29 + 3 nodes: axpy covers 2147483660 values with 8388609 blocks",
      {"launch axpy blocks=8388609 n=2147483660 Axpy a=1.5 x=" + V + "+0 y=" + V + "+34359738560"});
  be->spmv(A, v + len, v);
  s.did("2^29 + 3 nodes: spmv covers 536870915 rows with 2097153 blocks",
      {"launch spmv blocks=2097153 n=536870915 SpmvBsr4 rp=B0+0 cp=B1+0 K=" + K + "+0 U=" + V
      + "+17179869280 KU=" + V + "+0"});
  const std::vector<double> coef = {0.5, -0.25};
  be->maxpy(A, v, 2, coef.data(), v + 2 * len);
  const std::string Cf = log.newest();
  s.did("2^29 + 3 nodes: maxpy over two vectors of 2147483660 values",
      {"alloc maxpy 16 = " + Cf, "upload maxpy " + Cf + "+0 16",
          "launch maxpy blocks=8388609 n=2147483660 Maxpy U=" + V + "+0 coef=" + Cf + "+0 w=" + V
          + "+34359738560 len=2147483660 count=2"});

  // Reductions over the 4*(2^29 + 1) owned values: 512 blocks per segment.
  double r = be->dot(A, v, v + len);
  const std::string P = log.newest();
  s.did("2^29 + 3 nodes: dot runs on 512 blocks and copies 512 partial sums back",
      {"alloc dot 4096 = " + P, "reduce dot blocks=512 grid=512x256 partial=" + P + "+0 Dot u=" + V + "+0 v=" + V
      + "+17179869280 n=2147483652",
          "download dot " + P + "+0 4096"});
  check(r == 131328.0 && log.gridAsked.size() == 1 && log.gridAsked[0] == 2147483652ull,
      name + ": dot asks for the grid of 2147483652 terms and adds its 512 partial sums", spy_real(r));

  // 251 segments with 512 blocks each.
  double* U = be->vec_create(A, 251);
  const std::string B = log.newest();
  std::vector<double> out(252, 77.0);
  be->mdot(A, U, 251, v, out.data());
  const std::string P2 = log.newest();
  s.did("2^29 + 3 nodes: mdot with 251 vectors runs on 128512 blocks",
      {"alloc vec_create 4312147189280 = " + B, "free mdot " + P, "alloc mdot 1028096 = " + P2,
          "reduce mdot blocks=128512 grid=512x256 partial=" + P2 + "+0 Mdot U=" + B + "+0 w=" + V
          + "+0 len=2147483660 n=2147483652", "download mdot " + P2 + "+0 1028096"});
  size_t wrong = 0;
  for (size_t j = 0; j < 251; j++) {
    // The partial sums of the blocks 512*j .. 512*j + 511 are their numbers plus one.
    wrong += (out[j] == static_cast<double>(512 * 512 * j + 131328)) ? 0 : 1;
  }
  check(wrong == 0 && out[251] == 77.0, name
      + ": mdot adds, for each of the 251 vectors, the partial sums of its own 512 blocks",
      num(wrong) + " results are wrong");

  // 2^22 segments with 512 blocks each are 2^31 blocks: one more than a
  // grid has.
  double* many = nullptr;
  accepted(name + ": 2^22 vectors (2^56 bytes) are asked of the runtime", [&]() { many = be->vec_create(A, 4194304); });
  s.calls();
  {
    std::vector<double> results(4194304, 77.0);
    refused("spy", "mdot", "blocks", name
        + ": mdot with 2^22 vectors would need 2^31 blocks, one more than a grid has: it is "
        "refused, and the error names the back end and the operation",
        [&]() { be->mdot(A, many, 4194304, v, results.data()); });
    const std::vector<std::string> lines = s.calls();
    check(lines.empty() && results[0] == 77.0 && results[4194303] == 77.0, name
        + ": the refused mdot has asked the runtime for nothing and has written no result", num(lines.size()) + " calls");
    log.gridAsked.clear();
  }
  // 2^31 - 1 vectors of 2^31 values: their bytes do not fit into 64 bits.
  check_throws([&]() { be->maxpy(A, many, 2147483647, coef.data(), v); }, "[fsils_dev|maxpy",
      name + ": maxpy with 2^31 - 1 vectors, whose bytes 64 bits cannot count, is refused");
  check_throws([&]() { be->mdot(A, many, 2147483647, v, nullptr); }, "[fsils_dev|mdot",
      name + ": mdot with 2^31 - 1 vectors, whose bytes 64 bits cannot count, is refused");
  s.did("2^29 + 3 nodes: the refused maxpy and mdot have asked the runtime for nothing", {});
  m = be->memory_use();
  check(m.vectors == (3 + 251 + 4194304) * len * sizeof(double) && m.work == 16 + 1028096, name
      + ": memory_use adds up the bytes of all vectors and of the two buffers", num(m.vectors) + " and " + num(m.work));
  accepted(name + ": shutdown", [&]() { be->shutdown(); });
  check(log.live() == 0, name + ": nothing is left after shutdown");
  s.clean("2^29 + 3 nodes");
}

#endif

//----------
// test_spy
//----------
//
void test_spy()
{
  test_spy_calls();
  test_spy_sync();
  test_spy_no_nodes();
  test_spy_failures();
#if defined(FSILS_DEV_TEST_POSIX)
  test_spy_huge();
#else
  not_run("recording runtime, 2^29 + 3 nodes", "this system has no mmap to reserve address space with");
#endif
}

//======================================
// One back end: matrices and vectors
//======================================

//--------------
// make_backend
//--------------
// A new back end of the kind of this pass. A CUDA back end is told the
// place of this process among those of its node, as the solver layer tells
// it: the processes of a run are spread over the devices of the node, and
// each uses in part 1 the device it uses in part 2.
//
Backend* make_backend(const Pass& pass, const bool sync = false)
{
  Options o;
  o.grid_reduce = pass.grid;
  o.reverse = pass.reverse;
  o.sync = sync;
  if (pass.cuda) {
    o.local_rank = local_rank;
    o.local_size = local_size;
    o.node_size = node_size;
    return fsils_dev::make_cuda_backend(o);
  }
  return fsils_dev::make_host_backend(o);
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
    {
      // A request that is refused changes nothing: the matrix multiplies
      // with the values it had.
      const size_t len = be->vec_len(A);
      double* v = be->vec_create(A, 2);
      std::vector<double> x(len), before_refusal(len, 0.0), after_refusal(len, 0.0);
      for (size_t i = 0; i < len; i++) {
        x[i] = 1.0 + 0.25 * static_cast<double>(i);
      }
      be->vec_upload(A, v, x.data());
      be->spmv(A, v, v + len);
      be->vec_download(A, before_refusal.data(), v + len);
      refused(pass, "matrix_set_values", "null", "matrix_set_values, dof " + num(dof)
          + ": null values for a matrix with blocks are refused", [&]() { be->matrix_set_values(A, nullptr); });
      accepted("spmv, " + where + ": the matrix still has values after null values were refused",
          [&]() { be->spmv(A, v, v + len); });
      be->vec_download(A, after_refusal.data(), v + len);
      check(before_refusal[0] != 0.0 && std::memcmp(before_refusal.data(), after_refusal.data(), len * sizeof(double)) == 0,
          "spmv, " + where + ": and gives the product with the values the matrix had before the refusal");
      be->vec_destroy(v);
    }
    accepted("matrix_destroy, " + where + ": a null matrix is accepted and nothing happens",
        [&]() { be->matrix_destroy(nullptr); });
    now = be->memory_use();
    check(now.matrices - before.matrices == bytes, "matrix_destroy, " + where + ": destroying null releases nothing");
    be->matrix_destroy(A);
    now = be->memory_use();
    check(now.matrices == before.matrices && now.vectors == before.vectors && now.work == before.work,
        "matrix_destroy, " + where + ": the device memory of the matrix is given back",
        num(now.matrices) + " bytes of matrices are left, " + num(before.matrices) + " before");
    refused(pass, "matrix_destroy", "destroyed", "matrix_destroy, dof " + num(dof)
        + ": a matrix that was destroyed before is refused", [&]() { be->matrix_destroy(A); });
    refused(pass, "vec_len", "destroyed", "vec_len, dof " + num(dof) + ": a destroyed matrix is refused",
        [&]() { be->vec_len(A); });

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

  {
    const MemoryUse before = be->memory_use();
    Meter meter(be);
    for (const StructureCase& c : invalid_structures()) {
      refused(pass, "matrix_create", c.part, "matrix_create: " + c.name + ": refused", [&]() {
        Matrix* B = be->matrix_create(c.dof, c.nNo, c.mynNo, c.nnz, c.nullRowPtr ? nullptr : c.rowPtr.data(),
            c.nullColPtr ? nullptr : c.colPtr.data());
        be->matrix_destroy(B);
      });
    }
    const MemoryUse now = be->memory_use();
    check(now.matrices == before.matrices && now.vectors == before.vectors && now.work == before.work,
        "matrix_create" + tag + ": a refused structure leaves no device memory behind");
    meter.advanced(0, 0, 0, "matrix_create" + tag + ": a refused structure is not copied to the device");
  }

  // A matrix of another back end.
  {
    const StructureCase ok;
    std::unique_ptr<Backend> other(make_backend(pass));
    Matrix* F = other->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    refused(pass, "matrix_destroy", "another back end", "matrix_destroy: the matrix of another back end is refused",
        [&]() { be->matrix_destroy(F); });
    refused(pass, "vec_len", "another back end", "vec_len: the matrix of another back end is refused",
        [&]() { be->vec_len(F); });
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
    check(len == static_cast<size_t>(dof) * 5, "vec_len, dof " + num(dof) + ", 5 nodes" + tag + ": "
        + num(dof * 5) + " values");

    refused(pass, "vec_create", "", "vec_create, dof " + num(dof) + ": a request for no vectors is refused",
        [&]() { be->vec_destroy(be->vec_create(A, 0)); });

    const MemoryUse before = be->memory_use();
    Meter meter(be);
    double* d = be->vec_create(A, 4);
    check(d != nullptr, "vec_create, dof " + num(dof) + tag + ": four vectors, the handle is not null");
    meter.advanced(0, 0, 0, "vec_create, dof " + num(dof) + tag
        + ": nothing is launched or copied (the contents are undefined)");
    MemoryUse now = be->memory_use();
    check(now.vectors - before.vectors == 4 * vecBytes && now.matrices == before.matrices && now.work == before.work,
        "memory_use, dof " + num(dof) + tag + ": four vectors take 4*dof*nNo*8 bytes of vector memory and nothing else",
        num(now.vectors - before.vectors) + " bytes, expected " + num(4 * vecBytes));

    if (!pass.cuda) {
      check(reinterpret_cast<std::uintptr_t>(d) >= HOST_FIRST_HANDLE,
          "vec_create, dof " + num(dof) + tag
          + ": the handle of the host back end is a number from 0x0060000000000000 upward");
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
    meter.advanced(0, 4, 0, "vec_upload, dof " + num(dof) + tag
        + ": one copy to the device per vector, nothing is launched");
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
    meter.advanced(0, 0, 4, "vec_download, dof " + num(dof) + tag
        + ": one copy to the host per vector, nothing is launched");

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
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof)
        + ": the handle of the second vector of a block is refused",
        [&]() { be->vec_destroy(d + len); });
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": a handle one value into a block is refused",
        [&]() { be->vec_destroy(d + 1); });
    if (!pass.cuda) {
      refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof)
          + ": the handle one vector past the end of a block is refused",
          [&]() { be->vec_destroy(d + 4 * len); });
    }
    now = be->memory_use();
    check(now.vectors - before.vectors == 4 * vecBytes, "vec_destroy, dof " + num(dof) + tag
        + ": a refused request releases nothing");
    compare(pass, where, "the vectors are untouched by refused requests to destroy them", data, fetch(guards));
    be->vec_destroy(d);
    now = be->memory_use();
    check(now.vectors == before.vectors, "vec_destroy, dof " + num(dof) + tag + ": the vector memory is given back",
        num(now.vectors) + " bytes are left, " + num(before.vectors) + " before");
    refused(pass, "vec_destroy", "", "vec_destroy, dof " + num(dof) + ": a second time is refused",
        [&]() { be->vec_destroy(d); });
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
      refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof)
          + ": the handle one vector past the end of a block is refused",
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
    check(z != nullptr && y != nullptr && z != y, "vec_create, " + where
        + ": vectors without values still have handles of their own");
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
    // On a device the next block may start anywhere, also right there.
    if (!pass.cuda || z + 2 != y) {
      refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof)
          + ", no nodes: a handle two values after the vector is refused",
          [&]() { be->vec_zero(A, z + 2); });
    }
    be->vec_destroy(z);
    refused(pass, "vec_zero", "", "vec_zero, dof " + num(dof) + ", no nodes: a destroyed vector is refused",
        [&]() { be->vec_zero(A, z); });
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
// spmv, the element-wise operations, dot and mdot on one matrix. The
// matrices marked 'big' are there for their reductions (511 and 512 blocks
// per segment); the other operations are run on them once, in their
// shortest form, because their vectors are large.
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
  meter.advanced(0, (M.nNo > 0 ? 1 : 0) + (M.nnz > 0 ? 1 : 0), 0,
      title("matrix_create", "rowPtr and colPtr are copied, nothing is launched"));
  check(be->vec_len(A) == len, title("vec_len", "dof*nNo values"), num(be->vec_len(A)));

  //------
  // spmv
  //------
  {
    Mirror v(be, A, big ? 2 : 3, state);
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
    v.same(pass, "spmv" + at, "y = K x for every row; the other vectors of the block are unchanged");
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
  if (big) {
    Mirror v(be, A, 2, state);
    const double a = random_value(state);
    Meter m(be);
    be->axpy(A, a, v.vec(0), v.vec(1));
    m.advanced(launch, 0, 0, title("axpy", "one launch, no copy"));
    for (size_t t = 0; t < len; t++) {
      v.host(1)[t] = v.host(1)[t] + a * v.host(0)[t];
    }
    v.same(pass, "axpy" + at, "y = y + a x for all dof*nNo values; x unchanged");
  } else {
    const size_t count = 6;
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

    m.restart();
    be->copy(A, v.vec(last), v.vec(1));
    m.advanced(launch, 0, 0, title("copy", "one launch, no copy to or from the host"));
    for (size_t t = 0; t < len; t++) {
      v.host(1)[t] = v.host(last)[t];
    }
    v.same(pass, "copy" + at, "y = x for all dof*nNo values; the other vectors of the block unchanged");

    {
      a = random_value(state);
      m.restart();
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

      // The divisor. For most divisors about a quarter of the values have
      // other bits when divided by a than when multiplied with 1/a; for one
      // whose inverse is rounded by very little none has, and then another
      // divisor is drawn.
      size_t differs = 0;
      for (int draw = 0; draw < 100; draw++) {
        a = 3.0 + random_value(state);
        differs = 0;
        for (size_t t = 0; t < len; t++) {
          differs += (v.host(4)[t] / a != v.host(4)[t] * (1.0 / a)) ? 1 : 0;
        }
        if (differs > 0 || len < 100) {
          break;
        }
      }
      m.restart();
      be->div(A, a, v.vec(4));
      m.advanced(launch, 0, 0, title("div", "one launch, no copy"));
      for (size_t t = 0; t < len; t++) {
        v.host(4)[t] = v.host(4)[t] / a;
      }
      v.same(pass, "div" + at, "x = x / a, a division and not a multiplication with 1/a");
      if (len >= 100) {
        check(differs > 0, title("div", "the data of the test tell x/a from x*(1/a)"), num(differs) + " of "
            + num(len) + " values");
      }
      be->div(A, a, v.vec(last));
      for (size_t t = 0; t < len; t++) {
        v.host(last)[t] = v.host(last)[t] / a;
      }
      v.same(pass, "div" + at, "on the last vector of a block");

      m.restart();
      be->sub_rev(A, v.vec(2), v.vec(3));
      m.advanced(launch, 0, 0, title("sub_rev", "one launch, no copy"));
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
  if (!big) {
    const size_t most = 5;
    Mirror v(be, A, most + 2, state);
    const std::vector<double> coef = random_vector(most, state);
    const size_t counts[] = {0, 1, 2, 5};
    for (const size_t count : counts) {
      // w is the vector right after the 'count' vectors, as in GMRES.
      const size_t iw = (count == 0) ? 0 : 1 + count;
      Mirror single(be, A, most + 2, state);
      single.h = v.h;
      single.put();
      Meter m(be);
      be->maxpy(A, v.vec(1), static_cast<int>(count), count > 0 ? coef.data() : nullptr, v.vec(iw));
      m.advanced(count > 0 ? launch : 0, count > 0 ? launch : 0, 0, title("maxpy", num(count)
          + " vectors: one launch and one copy of the coefficients, whatever the number of vectors"));
      for (size_t j = 0; j < count; j++) {
        for (size_t t = 0; t < len; t++) {
          v.host(iw)[t] = v.host(iw)[t] + coef[j] * v.host(1 + j)[t];
        }
      }
      v.same(pass, "maxpy" + at, num(count)
          + " vectors: w = w + sum of coef[j] U_j, added one by one; the other vectors unchanged");
      for (size_t j = 0; j < count; j++) {
        be->axpy(A, coef[j], single.vec(1 + j), single.vec(iw));
      }
      const std::vector<double> one = single.get();
      const std::vector<double> all = v.get();
      check_same_bits(one.data(), all.data(), one.size(), title("maxpy", num(count) + " vectors: the bits of " + num(count)
          + " successive calls of axpy"));
    }
    // w before the vectors.
    be->maxpy(A, v.vec(2), 3, coef.data() + 1, v.vec(1));
    for (size_t j = 0; j < 3; j++) {
      for (size_t t = 0; t < len; t++) {
        v.host(1)[t] = v.host(1)[t] + coef[1 + j] * v.host(2 + j)[t];
      }
    }
    v.same(pass, "maxpy" + at, "3 vectors, w is the vector right before them");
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
      if (big && o.i != o.j && o.i != 0) {
        continue;
      }
      Meter m(be);
      const double got = be->dot(A, v.vec(o.i), v.vec(o.j));
      m.advanced(reduce, 0, reduce,
          title("dot", std::string(o.name) + ": one launch and one copy of the partial sums, none without owned values"));
      const double ref = reference_dot(pass, v.host(o.i), v.host(o.j), owned);
      compare(pass, "dot" + at, std::string(o.name)
          + ", the dof*mynNo values of the owned nodes and no others", &ref, &got, 1);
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
      if (big && count != most) {
        continue;
      }
      std::vector<double> out(most + 2, 77.0);
      Meter m(be);
      be->mdot(A, v.vec(0), static_cast<int>(count), v.vec(most), out.data());
      m.advanced(count > 0 ? reduce : 0, 0, count > 0 ? reduce : 0, title("mdot", num(count)
          + " vectors: one launch and one copy of the partial sums for all of them"));
      std::vector<double> ref(most + 2, 77.0);
      for (size_t j = 0; j < count; j++) {
        ref[j] = reference_dot(pass, v.host(j), v.host(most), owned);
      }
      compare(pass, "mdot" + at, num(count)
          + " vectors: out[j] = U_j . w over the owned values; nothing written beyond 'count' results",
          ref, out);
      std::vector<double> single(most + 2, 77.0);
      for (size_t j = 0; j < count; j++) {
        single[j] = be->dot(A, v.vec(j), v.vec(most));
      }
      compare(pass, "mdot" + at, num(count) + " vectors: what dot gives for each of them", single, out);
    }
    if (!big) {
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
      compare(pass, "mdot, 251 vectors, " + M.tag,
          "out[j] = U_j . w over the owned values; nothing written beyond", ref, out);
    }
    be->matrix_destroy(A);
  }
}

//==============================
// One back end: halo exchange
//==============================

//-----------
// HaloLists
//-----------
// The lists of matrix_set_halo.
//
struct HaloLists
{
  int nPack = 0;
  int nHalo = 0;
  std::vector<int> packNode;
  std::vector<int> haloNode;
  std::vector<int> haloOff;
  std::vector<int> haloPos;
  std::string tag;

  void finish()
  {
    nPack = static_cast<int>(packNode.size());
    nHalo = static_cast<int>(haloNode.size());
    tag = num(nPack) + " buffer positions for " + num(nHalo) + " nodes";
  }
};

//-----------
// make_halo
//-----------
// nPack buffer positions for nDistinct of the nNo nodes, each of them at
// least once, in a random order; the halo nodes in another random order,
// each with its positions ascending.
//
HaloLists make_halo(const int nNo, const int nPack, const int nDistinct, const std::uint64_t seed)
{
  HaloLists L;
  std::uint64_t state = seed;
  std::vector<int> pool = shuffled(static_cast<size_t>(nNo), state);
  pool.resize(static_cast<size_t>(nDistinct));
  L.packNode.resize(static_cast<size_t>(nPack));
  const std::vector<int> place = shuffled(static_cast<size_t>(nPack), state);
  for (size_t k = 0; k < static_cast<size_t>(nPack); k++) {
    const size_t which = (k < pool.size()) ? k : random_below(state, pool.size());
    L.packNode[static_cast<size_t>(place[k])] = pool[which];
  }
  const std::vector<int> order = shuffled(pool.size(), state);
  L.haloOff.push_back(0);
  for (size_t h = 0; h < pool.size(); h++) {
    const int node = pool[static_cast<size_t>(order[h])];
    L.haloNode.push_back(node);
    for (int p = 0; p < nPack; p++) {
      if (L.packNode[static_cast<size_t>(p)] == node) {
        L.haloPos.push_back(p);
      }
    }
    L.haloOff.push_back(static_cast<int>(L.haloPos.size()));
  }
  L.finish();
  return L;
}

//----------
// HaloCase
//----------
// Halo lists with one thing wrong, and what the error has to say. The
// lists to start from are valid for 300 nodes: node 5 is sent to two
// processes.
//
struct HaloCase
{
  std::string name;
  std::string part;
  int nPack = 4;
  int nHalo = 3;
  std::vector<int> packNode = {5, 6, 5, 9};
  std::vector<int> haloNode = {5, 6, 9};
  std::vector<int> haloOff = {0, 2, 3, 4};
  std::vector<int> haloPos = {0, 2, 1, 3};
  int nullList = -1;  // 0 packNode, 1 haloNode, 2 haloOff, 3 haloPos
};

std::vector<HaloCase> invalid_halos()
{
  std::vector<HaloCase> cases;
  auto add = [&](const std::string& name, const std::string& part) -> HaloCase& {
    cases.push_back(HaloCase());
    cases.back().name = name;
    cases.back().part = part;
    return cases.back();
  };
  // 'part' is what the error has to say, so that the rule that spoke is
  // the rule the case is about.
  {
    HaloCase& c = add("-1 buffer positions", "invalid sizes nPack = -1");
    c.nPack = -1;
    c.nHalo = 0;
  }
  add("-1 halo nodes", "invalid sizes nPack = 4, nHalo = -1").nHalo = -1;
  add("more halo nodes than buffer positions", "invalid sizes nPack = 4, nHalo = 5").nHalo = 5;
  add("buffer positions but no halo node", "invalid sizes nPack = 4, nHalo = 0").nHalo = 0;
  add("packNode is null", "list is null").nullList = 0;
  add("haloNode is null", "list is null").nullList = 1;
  add("haloOff is null", "list is null").nullList = 2;
  add("haloPos is null", "list is null").nullList = 3;
  add("buffer position 1 is for node -1", "buffer position 1 is for node -1").packNode = {5, -1, 5, 9};
  add("buffer position 3 is for node 300 of 300", "buffer position 3 is for node 300").packNode = {5, 6, 5, 300};
  add("the positions of the first halo node start at 1", "run from 1 to 4").haloOff = {1, 2, 3, 4};
  add("the positions of the halo nodes end at 3 of 4", "run from 0 to 3").haloOff = {0, 2, 3, 3};
  add("the positions of the halo nodes end at 5 of 4", "run from 0 to 5").haloOff = {0, 2, 3, 5};
  add("halo node -1", "halo node -1 is outside").haloNode = {5, 6, -1};
  add("halo node 300 of 300", "halo node 300 is outside").haloNode = {5, 6, 300};
  {
    HaloCase& c = add("a halo node listed twice, each time with one of its positions", "halo node 5 is listed twice");
    c.nHalo = 4;
    c.haloNode = {5, 6, 5, 9};
    c.haloOff = {0, 1, 2, 3, 4};
    c.haloPos = {0, 1, 2, 3};
  }
  {
    HaloCase& c = add("a halo node without a position", "halo node 6 has the positions 2 to 2");
    c.packNode = {5, 5, 9, 9};
    c.haloOff = {0, 2, 2, 4};
    c.haloPos = {0, 1, 2, 3};
  }
  add("the positions of a halo node run backwards", "halo node 6 has the positions 2 to 1").haloOff = {0, 2, 1, 4};
  add("the positions of a halo node run past the end of the buffer",
      "halo node 5 has the positions 0 to 5").haloOff = {0, 5, 3, 4};
  add("a halo node reads buffer position -1", "reads buffer position -1 of 4").haloPos = {0, 2, -1, 3};
  add("a halo node reads buffer position 4 of 4", "reads buffer position 4 of 4").haloPos = {0, 2, 1, 4};
  add("a halo node reads the buffer position of another node", "position 1, which belongs to node 6").haloPos = {0, 1, 2, 3};
  add("the buffer positions of a halo node descend", "halo node 5 are not ascending").haloPos = {2, 0, 1, 3};
  {
    HaloCase& c = add("a halo node reads one buffer position twice", "halo node 5 are not ascending");
    c.packNode = {5, 5, 6, 9};
    c.haloPos = {0, 0, 2, 3};
  }
  return cases;
}

void send_halo(Backend* be, Matrix* A, const HaloCase& c)
{
  be->matrix_set_halo(A, c.nPack, c.nullList == 0 ? nullptr : c.packNode.data(), c.nHalo,
      c.nullList == 1 ? nullptr : c.haloNode.data(), c.nullList == 2 ? nullptr : c.haloOff.data(),
      c.nullList == 3 ? nullptr : c.haloPos.data());
}

//-----------
// test_halo
//-----------
// matrix_set_halo, halo_pack and halo_unpack_add.
//
void test_halo(Pass& pass)
{
  Backend* be = pass.be;
  const int nNo = 300;

  for (int dof = 3; dof <= 4; dof++) {
    const size_t nd = static_cast<size_t>(dof);
    const std::string d = ", dof " + num(dof);
    const MemoryUse atStart = be->memory_use();
    const HostMatrix M = make_matrix(dof, nNo, 250, 0, 0, seed_of(300 + nd));
    Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
    const size_t len = M.len();
    std::uint64_t state = seed_of(310 + nd);
    {
      Mirror v(be, A, 3, state);  // the vector in the middle is the one that is exchanged

      // No lists yet: nothing to pack.
      {
        Meter m(be);
        accepted("halo_pack and halo_unpack_add" + d + ", " + pass.tag
            + ": accepted before any lists were sent, also with null buffers",
            [&]() {
              be->halo_pack(A, v.vec(1), nullptr);
              be->halo_unpack_add(A, nullptr, v.vec(1));
            });
        m.advanced(0, 0, 0, "halo_pack and halo_unpack_add" + d + ", " + pass.tag
            + ": without lists nothing is launched or copied");
        v.same(pass, "halo_unpack_add" + d + ", no lists", "the vectors are unchanged");
      }

      struct Size
      {
        int nPack, nDistinct;
      };
      const Size sizes[] = {{1, 1}, {2, 1}, {2, 2}, {255, 255}, {256, 256}, {257, 257}, {255, 100}, {256, 100},
          {257, 100}, {600, 255}, {600, 256}, {600, 257}, {513, 3}, {700, 300}, {40, 30}};
      bool first = true;
      size_t ordered = 0;
      for (const Size& z : sizes) {
        const HaloLists L = make_halo(nNo, z.nPack, z.nDistinct,
            seed_of(320 + nd + 10 * static_cast<size_t>(z.nPack + z.nDistinct)));
        const std::string at = d + ", " + L.tag;
        const size_t nPack = static_cast<size_t>(L.nPack);
        const size_t n = nd * nPack;
        const MemoryUse before = be->memory_use();
        Meter m(be);
        be->matrix_set_halo(A, L.nPack, L.packNode.data(), L.nHalo, L.haloNode.data(), L.haloOff.data(), L.haloPos.data());
        m.advanced(0, 4, 0, "matrix_set_halo" + at + ", " + pass.tag
            + ": the four lists are copied to the device, nothing is launched");
        if (first) {
          const MemoryUse now = be->memory_use();
          const size_t lists = (2 * nPack + 2 * static_cast<size_t>(L.nHalo) + 1) * sizeof(int);
          check(now.matrices - before.matrices == lists && now.work - before.work == n * sizeof(double)
              && now.vectors == before.vectors, "memory_use" + at + ", " + pass.tag
              + ": the halo lists are matrix memory (2*nPack + 2*nHalo + 1 integers), "
              "the buffer is work memory (dof*nPack values)", num(now.matrices - before.matrices) + " and "
              + num(now.work - before.work) + " bytes");
          first = false;
        }

        std::vector<double> buf(n + 2, 77.0);
        std::vector<double> ref(n + 2, 77.0);
        m.restart();
        be->halo_pack(A, v.vec(1), buf.data() + 1);
        m.advanced(1, 0, 1, "halo_pack" + at + ", " + pass.tag + ": one launch and one copy to the host");
        for (size_t p = 0; p < nPack; p++) {
          for (size_t l = 0; l < nd; l++) {
            ref[1 + nd * p + l] = v.host(1)[nd * static_cast<size_t>(L.packNode[p]) + l];
          }
        }
        compare(pass, "halo_pack" + at, "buf(:, p) = x(:, packNode[p]); dof*nPack values and nothing around them", ref, buf);
        v.same(pass, "halo_pack" + at, "the vectors are unchanged");

        // The values received: a node with several positions gets them
        // added in ascending position, as fsils_commuv does.
        const std::vector<double> in = random_vector(n, state);
        m.restart();
        be->halo_unpack_add(A, in.data(), v.vec(1));
        m.advanced(1, 1, 0, "halo_unpack_add" + at + ", " + pass.tag + ": one copy to the device and one launch");
        std::vector<double> descending(v.host(1), v.host(1) + len);
        for (size_t p = 0; p < nPack; p++) {
          const size_t up = nd * static_cast<size_t>(L.packNode[p]);
          const size_t q = nPack - 1 - p;
          const size_t down = nd * static_cast<size_t>(L.packNode[q]);
          for (size_t l = 0; l < nd; l++) {
            v.host(1)[up + l] = v.host(1)[up + l] + in[nd * p + l];
            descending[down + l] = descending[down + l] + in[nd * q + l];
          }
        }
        ordered += bit_differences(descending.data(), v.host(1), len);
        v.same(pass, "halo_unpack_add" + at,
            "x(:, node) += buf(:, p) in ascending buffer position; the other nodes and vectors unchanged");
      }
      check(ordered > 0, "halo_unpack_add" + d + ", " + pass.tag
          + ": the data of the test give other bits when a node adds its positions in descending order",
          num(ordered) + " values");

      // One node, three positions, and values for which every other order
      // of the additions gives another result: ((1 + 1e-16) + 1e-16) - 1 = 0.
      {
        const int packNode[3] = {7, 7, 7};
        const int haloNode[1] = {7};
        const int haloOff[2] = {0, 3};
        const int haloPos[3] = {0, 1, 2};
        be->matrix_set_halo(A, 3, packNode, 1, haloNode, haloOff, haloPos);
        std::vector<double> in(3 * nd);
        for (size_t l = 0; l < nd; l++) {
          v.host(1)[nd * 7 + l] = 1.0;
          in[l] = 1e-16;
          in[nd + l] = 1e-16;
          in[2 * nd + l] = -1.0;
        }
        v.put(1);
        be->halo_unpack_add(A, in.data(), v.vec(1));
        for (size_t l = 0; l < nd; l++) {
          v.host(1)[nd * 7 + l] = 0.0;
        }
        v.same(pass, "halo_unpack_add" + d + ", one node with the positions 0, 1, 2",
            "1 + 1e-16 + 1e-16 - 1 added in this order is 0 (in any other order it is not)");
      }

      // Lists with one thing wrong.
      for (const HaloCase& c : invalid_halos()) {
        refused(pass, "matrix_set_halo", c.part, "matrix_set_halo" + d + ": " + c.name + ": refused",
            [&]() { send_halo(be, A, c); });
      }
      {
        const HaloCase ok;
        accepted("matrix_set_halo" + d + ", " + pass.tag + ": valid lists are accepted after refused ones",
            [&]() { send_halo(be, A, ok); });
        std::vector<double> buf(nd * 4, 77.0);
        std::vector<double> ref(nd * 4, 77.0);
        be->halo_pack(A, v.vec(1), buf.data());
        for (size_t p = 0; p < 4; p++) {
          for (size_t l = 0; l < nd; l++) {
            ref[nd * p + l] = v.host(1)[nd * static_cast<size_t>(ok.packNode[p]) + l];
          }
        }
        compare(pass, "halo_pack" + d + ", 4 buffer positions for 3 nodes",
            "the lists that were sent last are the ones in use", ref, buf);
        // A call that is refused changes nothing: the lists sent before it
        // are still the ones in use.
        refused(pass, "matrix_set_halo", "", "matrix_set_halo" + d + ": lists that are not valid are refused when the matrix has lists",
            [&]() { send_halo(be, A, invalid_halos().back()); });
        std::fill(buf.begin(), buf.end(), 77.0);
        be->halo_pack(A, v.vec(1), buf.data());
        compare(pass, "halo_pack" + d + ", 4 buffer positions for 3 nodes, after refused lists",
            "the lists that were sent before the refusal are still in use", ref, buf);
        refused(pass, "halo_pack", "null", "halo_pack" + d + ": a null buffer is refused when there are positions to pack",
            [&]() { be->halo_pack(A, v.vec(1), nullptr); });
        refused(pass, "halo_unpack_add", "null", "halo_unpack_add" + d
            + ": a null buffer is refused when there are positions to unpack",
            [&]() { be->halo_unpack_add(A, nullptr, v.vec(1)); });
      }

      // Lists without positions switch the exchange off again.
      {
        accepted("matrix_set_halo" + d + ", " + pass.tag + ": no buffer positions and null lists are accepted",
            [&]() { be->matrix_set_halo(A, 0, nullptr, 0, nullptr, nullptr, nullptr); });
        std::vector<double> buf(nd * 4, 77.0);
        const std::vector<double> untouched(nd * 4, 77.0);
        Meter m(be);
        be->halo_pack(A, v.vec(1), buf.data());
        be->halo_unpack_add(A, buf.data(), v.vec(1));
        m.advanced(0, 0, 0, "halo_pack and halo_unpack_add" + d + ", " + pass.tag
            + ": with no buffer positions nothing is launched or copied");
        compare(pass, "halo_pack" + d + ", no buffer positions", "the host buffer is not written", untouched, buf);
        v.same(pass, "halo_unpack_add" + d + ", no buffer positions", "the vectors are unchanged");
      }
    }
    be->matrix_destroy(A);
    const MemoryUse atEnd = be->memory_use();
    check(atEnd.matrices == atStart.matrices && atEnd.work == atStart.work && atEnd.vectors == atStart.vectors,
        "matrix_destroy" + d + ", " + pass.tag + ": the halo lists and the halo buffer are given back with the matrix",
        num(atEnd.matrices) + " and " + num(atEnd.work) + " bytes are left, " + num(atStart.matrices) + " and "
        + num(atStart.work) + " before");
  }
}

//===============================
// One back end: coupled faces
//===============================

//-----------
// FaceLists
//-----------
// The lists of matrix_set_faces.
//
struct FaceLists
{
  int nFaces = 0;
  int ncomp = 0;
  std::vector<int> gOff, gNode, sOff, sNode;
  std::vector<double> gVal, sVal;
  std::string tag;
};

//------------
// make_faces
//------------
// One face for every entry of 'gather' and 'scatter', with that many
// entries. Gather nodes are random and often repeated ("a node may appear
// more than once"); the scatter nodes of all faces are distinct. The first
// scatter value is 0.1: with the coefficient 0.2 and the sum 0.3 the two
// ways to associate the product differ in the last bit.
//
FaceLists make_faces(const int nNo, const int ncomp, const std::vector<int>& gather, const std::vector<int>& scatter,
    const std::uint64_t seed)
{
  FaceLists F;
  std::uint64_t state = seed;
  F.nFaces = static_cast<int>(gather.size());
  F.ncomp = ncomp;
  F.gOff.push_back(0);
  F.sOff.push_back(0);
  const std::vector<int> distinct = shuffled(static_cast<size_t>(nNo), state);
  for (size_t f = 0; f < gather.size(); f++) {
    for (int k = 0; k < gather[f]; k++) {
      const bool again = k > 0 && random_below(state, 4) == 0;
      F.gNode.push_back(again ? F.gNode.back() : static_cast<int>(random_below(state, static_cast<size_t>(nNo))));
    }
    for (int k = 0; k < scatter[f]; k++) {
      F.sNode.push_back(distinct[F.sNode.size()]);
    }
    F.gOff.push_back(static_cast<int>(F.gNode.size()));
    F.sOff.push_back(static_cast<int>(F.sNode.size()));
  }
  F.gVal = random_vector(static_cast<size_t>(ncomp) * F.gNode.size(), state);
  F.sVal = random_vector(static_cast<size_t>(ncomp) * F.sNode.size(), state);
  if (!F.sVal.empty()) {
    F.sVal[0] = 0.1;
  }
  F.tag = num(F.nFaces) + " faces with " + num(ncomp) + " components, " + num(F.gNode.size()) + " gather and "
      + num(F.sNode.size()) + " scatter entries";
  return F;
}

void send_faces(Backend* be, Matrix* A, const FaceLists& F)
{
  be->matrix_set_faces(A, F.nFaces, F.ncomp, F.gOff.data(), F.gNode.data(), F.gVal.data(), F.sOff.data(), F.sNode.data(),
      F.sVal.data());
}

//------------------
// reference_gather
//------------------
// S[f] = sum over the gather entries of face f of gVal(:, e) . x(:, gNode[e]).
// A term of the sum is an entry: its ncomp products are added one by one.
// In the order of a grid the longest face decides the number of blocks.
//
std::vector<double> reference_gather(Pass& pass, const FaceLists& F, const size_t dof, const double* x)
{
  const size_t ncomp = static_cast<size_t>(F.ncomp);
  size_t longest = 0;
  for (int f = 0; f < F.nFaces; f++) {
    longest = std::max(longest, static_cast<size_t>(F.gOff[f + 1] - F.gOff[f]));
  }
  std::vector<double> S(static_cast<size_t>(F.nFaces));
  for (int f = 0; f < F.nFaces; f++) {
    const size_t first = static_cast<size_t>(F.gOff[f]);
    const size_t n = static_cast<size_t>(F.gOff[f + 1]) - first;
    S[static_cast<size_t>(f)] = reference_sum(pass, n, longest, [&](double s, const size_t k) {
      const size_t e = first + k;
      const size_t node = static_cast<size_t>(F.gNode[e]);
      for (size_t i = 0; i < ncomp; i++) {
        s = s + F.gVal[ncomp * e + i] * x[dof * node + i];
      }
      return s;
    });
  }
  return S;
}

//-------------------
// reference_scatter
//-------------------
// y(:, sNode[e]) += sVal(:, e) * coef[f] * S[f], the products taken from
// the left. Returns the number of products for which the other association
// would give other bits.
//
size_t reference_scatter(const FaceLists& F, const size_t dof, const double* coef, const double* S, double* y)
{
  const size_t ncomp = static_cast<size_t>(F.ncomp);
  size_t differs = 0;
  for (int f = 0; f < F.nFaces; f++) {
    for (int e = F.sOff[f]; e < F.sOff[f + 1]; e++) {
      const size_t node = static_cast<size_t>(F.sNode[static_cast<size_t>(e)]);
      for (size_t i = 0; i < ncomp; i++) {
        const double s = F.sVal[ncomp * static_cast<size_t>(e) + i];
        const double left = (s * coef[f]) * S[f];
        const double right = s * (coef[f] * S[f]);
        differs += (left != right) ? 1 : 0;
        y[dof * node + i] = y[dof * node + i] + left;
      }
    }
  }
  return differs;
}

//----------
// FaceCase
//----------
// Face lists with one thing wrong, and what the error has to say. The
// lists to start from are valid for 6000 nodes: two faces, two components,
// the gather list of face 0 holds node 4 twice.
//
struct FaceCase
{
  std::string name;
  std::string part;
  int nFaces = 2;
  int ncomp = 2;
  std::vector<int> gOff = {0, 2, 3};
  std::vector<int> gNode = {4, 4, 9};
  std::vector<int> sOff = {0, 1, 3};
  std::vector<int> sNode = {7, 8, 9};
  int nullList = -1;  // 0 gOff, 1 gNode, 2 gVal, 3 sOff, 4 sNode, 5 sVal
};

std::vector<FaceCase> invalid_faces(const int dof)
{
  std::vector<FaceCase> cases;
  auto add = [&](const std::string& name, const std::string& part) -> FaceCase& {
    cases.push_back(FaceCase());
    cases.back().name = name;
    cases.back().part = part;
    return cases.back();
  };
  // 'part' is what the error has to say, so that the rule that spoke is
  // the rule the case is about.
  add("-1 faces", "number of faces -1").nFaces = -1;
  add("0 components", "0 components per face entry").ncomp = 0;
  add("-1 components", "-1 components per face entry").ncomp = -1;
  add("more components than unknowns per node", num(dof + 1) + " components per face entry").ncomp = dof + 1;
  add("gOff is null", "offsets is null").nullList = 0;
  add("sOff is null", "offsets is null").nullList = 3;
  add("the gather entries start at 1", "the gather entries start at 1").gOff = {1, 2, 3};
  add("the scatter entries start at 1", "the scatter entries start at 1").sOff = {1, 1, 3};
  add("the gather entries of face 1 end before they start", "the gather entries of face 1 end before").gOff = {0, 2, 1};
  add("the scatter entries of face 1 end before they start", "the scatter entries of face 1 end before").sOff = {0, 2, 1};
  add("gNode is null", "gather entries is null").nullList = 1;
  add("gVal is null", "gather entries is null").nullList = 2;
  add("sNode is null", "scatter entries is null").nullList = 4;
  add("sVal is null", "scatter entries is null").nullList = 5;
  add("gather entry 1 is for node -1", "gather entry 1 is for node -1").gNode = {4, -1, 9};
  add("gather entry 2 is for node 6000 of 6000", "gather entry 2 is for node 6000").gNode = {4, 4, 6000};
  add("scatter entry 0 is for node -1", "scatter entry 0 is for node -1").sNode = {-1, 8, 9};
  add("scatter entry 2 is for node 6000 of 6000", "scatter entry 2 is for node 6000").sNode = {7, 8, 6000};
  add("a node twice in the scatter list of one face", "node 8 is updated by two").sNode = {7, 8, 8};
  add("a node in the scatter lists of two faces", "node 7 is updated by two").sNode = {7, 7, 9};
  add("a node in the scatter lists of two faces, with another entry between the two",
      "node 9 is updated by two").sNode = {9, 8, 9};
  return cases;
}

void send_faces(Backend* be, Matrix* A, const FaceCase& c)
{
  const std::vector<double> gVal(static_cast<size_t>(std::max(c.ncomp, 1)) * c.gNode.size(), 0.5);
  const std::vector<double> sVal(static_cast<size_t>(std::max(c.ncomp, 1)) * c.sNode.size(), 0.25);
  be->matrix_set_faces(A, c.nFaces, c.ncomp, c.nullList == 0 ? nullptr : c.gOff.data(),
      c.nullList == 1 ? nullptr : c.gNode.data(), c.nullList == 2 ? nullptr : gVal.data(),
      c.nullList == 3 ? nullptr : c.sOff.data(), c.nullList == 4 ? nullptr : c.sNode.data(),
      c.nullList == 5 ? nullptr : sVal.data());
}

//------------
// test_faces
//------------
// matrix_set_faces, bc_gather and bc_scatter.
//
void test_faces(Pass& pass)
{
  Backend* be = pass.be;
  const int nNo = 6000;

  for (int dof = 3; dof <= 4; dof++) {
    const size_t nd = static_cast<size_t>(dof);
    const std::string d = ", dof " + num(dof);
    const MemoryUse atStart = be->memory_use();
    const HostMatrix M = make_matrix(dof, nNo, 5000, 0, 0, seed_of(400 + nd));
    Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
    const size_t len = M.len();
    std::uint64_t state = seed_of(410 + nd);
    {
      Mirror v(be, A, 3, state);  // the faces work on the vector in the middle

      // No faces yet.
      {
        Meter m(be);
        accepted("bc_gather and bc_scatter" + d + ", " + pass.tag
            + ": accepted before any faces were sent, also with null arrays",
            [&]() {
              be->bc_gather(A, v.vec(1), nullptr);
              be->bc_scatter(A, nullptr, nullptr, v.vec(1));
            });
        m.advanced(0, 0, 0, "bc_gather and bc_scatter" + d + ", " + pass.tag
            + ": without faces nothing is launched or copied");
        v.same(pass, "bc_scatter" + d + ", no faces", "the vectors are unchanged");
      }

      struct Set
      {
        int ncomp;
        std::vector<int> gather, scatter;
      };
      const Set sets[] = {
          // ten faces, the longest with three blocks in the order of a grid; faces without entries
          {dof - 1, {0, 1, 255, 256, 257, 4095, 4096, 4097, 9000, 3}, {5, 0, 255, 1, 256, 3, 0, 257, 40, 0}},
          // the same again: lists are sent before every solve
          {dof - 1, {0, 1, 255, 256, 257, 4095, 4096, 4097, 9000, 3}, {5, 0, 255, 1, 256, 3, 0, 257, 40, 0}},
          // fewer and shorter faces, all unknowns
          {dof, {7, 0}, {3, 2}},
          // more faces than before, one component, 14 x 3 blocks
          {1, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 8200, 15}, {1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2}},
          // one face: 4096 and 4097 gather entries, 255, 256, 257 scatter entries
          {dof, {4096}, {255}}, {dof, {4097}, {256}}, {2, {1}, {257}}, {2, {1}, {1}},
          // gather only, scatter only, faces without any entry
          {dof, {5, 6}, {0, 0}}, {dof, {0, 0}, {4, 5}}, {dof, {0, 0, 0}, {0, 0, 0}},
      };
      bool first = true;
      size_t setNumber = 0;
      size_t associations = 0;
      MemoryUse afterFirst;
      for (const Set& set : sets) {
        const FaceLists F = make_faces(nNo, set.ncomp, set.gather, set.scatter, seed_of(420 + nd + 10 * setNumber));
        const std::string at = d + ", " + F.tag;
        const size_t nFaces = static_cast<size_t>(F.nFaces);
        const size_t ncomp = static_cast<size_t>(F.ncomp);
        const size_t nG = F.gNode.size();
        const size_t nS = F.sNode.size();
        const MemoryUse before = be->memory_use();
        Meter m(be);
        send_faces(be, A, F);
        {
          const Counters now = be->counters();
          check(now.launches == m.at.launches && now.downloads == m.at.downloads && now.uploads > m.at.uploads,
              "matrix_set_faces" + at + ", " + pass.tag + ": the lists are copied to the device, nothing is launched");
          const MemoryUse mem = be->memory_use();
          if (first) {
            const size_t lists = (nG + nS) * sizeof(int) + ncomp * (nG + nS) * sizeof(double);
            check(mem.matrices - before.matrices >= lists && mem.work >= before.work && mem.vectors == before.vectors,
                "memory_use" + at + ", " + pass.tag + ": the face lists are matrix memory, at least their nodes and values",
                num(mem.matrices - before.matrices) + " bytes, the lists have " + num(lists));
            afterFirst = mem;
          } else if (setNumber == 1) {
            check(mem.matrices == afterFirst.matrices && mem.work == afterFirst.work && mem.vectors == afterFirst.vectors,
                "memory_use" + at + ", " + pass.tag + ": sending the same faces again takes no further device memory");
          }
          first = false;
        }

        // Gather. The unknowns of a node beyond ncomp take no part: they
        // are NaN here.
        for (size_t t = 0; t < len; t++) {
          v.host(1)[t] = (t % nd < ncomp) ? random_value(state) : NaN;
        }
        v.put(1);
        std::vector<double> S(nFaces + 2, 77.0);
        std::vector<double> ref(nFaces + 2, 77.0);
        m.restart();
        be->bc_gather(A, v.vec(1), S.data() + 1);
        m.advanced(nG > 0 ? 1 : 0, 0, nG > 0 ? 1 : 0, "bc_gather" + at + ", " + pass.tag
            + ": one launch and one copy of the partial sums for all faces, none when no face has a gather entry");
        const std::vector<double> sums = reference_gather(pass, F, nd, v.host(1));
        std::copy(sums.begin(), sums.end(), ref.begin() + 1);
        compare(pass, "bc_gather" + at,
            "S[f] = g_f . x over the gather entries of face f; nFaces values and nothing around them", ref, S);
        v.same(pass, "bc_gather" + at, "the vectors are unchanged");

        // Scatter, with coefficients and sums of its own.
        for (size_t t = 0; t < len; t++) {
          v.host(1)[t] = random_value(state);
        }
        std::vector<double> coef = random_vector(nFaces, state);
        std::vector<double> sum = random_vector(nFaces, state);
        if (nS > 0) {
          // The first scatter entry: 0.1 * 0.2 * 0.3 added to 0.
          size_t f0 = 0;
          while (F.sOff[f0 + 1] == 0) {
            f0++;
          }
          coef[f0] = 0.2;
          sum[f0] = 0.3;
          v.host(1)[nd * static_cast<size_t>(F.sNode[0])] = 0.0;
        }
        v.put(1);
        m.restart();
        be->bc_scatter(A, coef.data(), sum.data(), v.vec(1));
        m.advanced(nS > 0 ? 1 : 0, nS > 0 ? 1 : 0, 0, "bc_scatter" + at + ", " + pass.tag
            + ": one copy of coefficients and sums and one launch, none when no face has a scatter entry");
        associations += reference_scatter(F, nd, coef.data(), sum.data(), v.host(1));
        v.same(pass, "bc_scatter" + at,
            "y(:, node) += (s * coef) * S for the scatter entries; unknowns beyond ncomp, other nodes and other vectors unchanged");
        setNumber++;
      }
      check((0.1 * 0.2) * 0.3 != 0.1 * (0.2 * 0.3) && associations > 0, "bc_scatter" + d + ", " + pass.tag
          + ": the data of the test contain products for which (s*coef)*S and s*(coef*S) differ in the last bit",
          num(associations) + " products");

      // Lists with one thing wrong. The faces sent last have no entries.
      for (const FaceCase& c : invalid_faces(dof)) {
        refused(pass, "matrix_set_faces", c.part, "matrix_set_faces" + d + ": " + c.name + ": refused",
            [&]() { send_faces(be, A, c); });
      }
      {
        const FaceCase ok;
        accepted("matrix_set_faces" + d + ", " + pass.tag
            + ": valid lists, a gather node twice, are accepted after refused ones",
            [&]() { send_faces(be, A, ok); });
        // gVal is 0.5 everywhere: S[0] = 0.5*(x0 + x1) of node 4, twice,
        // the two entries added as the back end of this pass adds the
        // entries of a face (FSILS one after the other, a grid as the sums
        // of two threads); the longest face has two entries.
        for (size_t t = 0; t < len; t++) {
          v.host(1)[t] = random_value(state);
        }
        v.put(1);
        double S[2] = {77.0, 77.0};
        be->bc_gather(A, v.vec(1), S);
        const double* x = v.host(1);
        double ref[2];
        ref[0] = reference_sum(pass, 2, 2, [&](double s, const size_t) {
          s = s + 0.5 * x[nd * 4];
          return s + 0.5 * x[nd * 4 + 1];
        });
        ref[1] = reference_sum(pass, 1, 2, [&](double s, const size_t) {
          s = s + 0.5 * x[nd * 9];
          return s + 0.5 * x[nd * 9 + 1];
        });
        compare(pass, "bc_gather" + d + ", 2 faces, node 4 twice in the gather list of face 0",
            "a repeated node is added twice", ref, S, 2);
        // A call that is refused changes nothing: the faces sent before it
        // are still the ones in use.
        refused(pass, "matrix_set_faces", "", "matrix_set_faces" + d + ": faces that are not valid are refused when the matrix has faces",
            [&]() { send_faces(be, A, invalid_faces(dof).back()); });
        double again[2] = {77.0, 77.0};
        be->bc_gather(A, v.vec(1), again);
        compare(pass, "bc_gather" + d + ", 2 faces, after refused faces",
            "the faces that were sent before the refusal are still in use", ref, again, 2);
        refused(pass, "bc_gather", "null", "bc_gather" + d + ": a null array for the sums is refused when there are faces",
            [&]() { be->bc_gather(A, v.vec(1), nullptr); });
        refused(pass, "bc_scatter", "null", "bc_scatter" + d
            + ": a null array of coefficients is refused when there are scatter entries",
            [&]() { be->bc_scatter(A, nullptr, S, v.vec(1)); });
        refused(pass, "bc_scatter", "null", "bc_scatter" + d
            + ": a null array of sums is refused when there are scatter entries",
            [&]() { be->bc_scatter(A, S, nullptr, v.vec(1)); });
      }

      // No faces again.
      {
        accepted("matrix_set_faces" + d + ", " + pass.tag + ": no faces and null lists are accepted",
            [&]() { be->matrix_set_faces(A, 0, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); });
        double S[2] = {77.0, 77.0};
        const double untouched[2] = {77.0, 77.0};
        Meter m(be);
        be->bc_gather(A, v.vec(1), S);
        be->bc_scatter(A, S, S, v.vec(1));
        m.advanced(0, 0, 0, "bc_gather and bc_scatter" + d + ", " + pass.tag
            + ": after the faces were taken away nothing is launched or copied");
        compare(pass, "bc_gather" + d + ", faces taken away", "no sum is written", untouched, S, 2);
        v.same(pass, "bc_scatter" + d + ", faces taken away", "the vectors are unchanged");
      }
    }
    be->matrix_destroy(A);
    const MemoryUse atEnd = be->memory_use();
    check(atEnd.matrices == atStart.matrices && atEnd.vectors == atStart.vectors,
        "matrix_destroy" + d + ", " + pass.tag + ": the face lists are given back with the matrix",
        num(atEnd.matrices) + " bytes of matrices are left, " + num(atStart.matrices) + " before");
  }
}

//==========================
// One back end: refusals
//==========================

//-----------
// Operation
//-----------
// An operation of the interface that takes one or two device vectors, and
// what it adds to the counters when it has work to do.
//
struct Operation
{
  const char* name;
  int vectors;     // device vectors among its arguments
  int firstCount;  // vectors that have to follow the first handle
  bool overlap;    // the second vector is written: it must not overlap the first
  size_t launches, uploads, downloads;
  std::function<void(Backend*, const Matrix*, double*, double*)> call;
};

// 'host' serves every operation as its host array; 64 values are enough
// for the matrix of test_setup().
std::vector<Operation> operations(std::vector<double>& host)
{
  double* h = host.data();
  return {
      {"vec_zero", 1, 1, false, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double*) { be->vec_zero(A, a); }},
      {"vec_upload", 1, 1, false, 0, 1, 0,
      [h](Backend* be, const Matrix* A, double* a, double*) { be->vec_upload(A, a, h); }},
      {"vec_download", 1, 1, false, 0, 0, 1,
      [h](Backend* be, const Matrix* A, double* a, double*) { be->vec_download(A, h, a); }},
      {"spmv", 2, 1, true, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double* b) { be->spmv(A, a, b); }},
      {"halo_pack", 1, 1, false, 1, 0, 1, [h](Backend* be, const Matrix* A, double* a, double*) { be->halo_pack(A, a, h); }},
      {"halo_unpack_add", 1, 1, false, 1, 1, 0,
          [h](Backend* be, const Matrix* A, double* a, double*) { be->halo_unpack_add(A, h, a); }},
      {"bc_gather", 1, 1, false, 1, 0, 1, [h](Backend* be, const Matrix* A, double* a, double*) { be->bc_gather(A, a, h); }},
      {"bc_scatter", 1, 1, false, 1, 1, 0,
          [h](Backend* be, const Matrix* A, double* a, double*) { be->bc_scatter(A, h, h + 8, a); }},
      {"dot", 2, 1, false, 1, 0, 1, [](Backend* be, const Matrix* A, double* a, double* b) { be->dot(A, a, b); }},
      {"mdot", 2, 2, false, 1, 0, 1, [h](Backend* be, const Matrix* A, double* a, double* b) { be->mdot(A, a, 2, b, h); }},
      {"axpy", 2, 1, true, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double* b) { be->axpy(A, 1.5, a, b); }},
      {"scal", 1, 1, false, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double*) { be->scal(A, 1.5, a); }},
      {"div", 1, 1, false, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double*) { be->div(A, 1.5, a); }},
      {"copy", 2, 1, true, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double* b) { be->copy(A, a, b); }},
      {"sub_rev", 2, 1, true, 1, 0, 0, [](Backend* be, const Matrix* A, double* a, double* b) { be->sub_rev(A, a, b); }},
      {"maxpy", 2, 2, true, 1, 1, 0, [h](Backend* be, const Matrix* A, double* a, double* b) { be->maxpy(A, a, 2, h, b); }},
  };
}

//-------
// Setup
//-------
// A matrix of 5 nodes with 3 unknowns that has values, halo lists and
// faces, so that every operation has work to do, and two blocks of
// vectors with finite values.
//
struct Setup
{
  HostMatrix M;
  Matrix* A = nullptr;
  size_t len = 0;
  double* g = nullptr;  // four vectors
  double* k = nullptr;  // three vectors

  void matrix_only(Backend* be)
  {
    M = make_matrix(3, 5, 4, 2, 1000, seed_of(500));
    A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
    len = be->vec_len(A);
    values(be, A);
    halo(be, A);
    faces(be, A);
  }

  void values(Backend* be, Matrix* X) const
  {
    be->matrix_set_values(X, M.val.data());
  }

  void halo(Backend* be, Matrix* X) const
  {
    const int packNode[3] = {1, 3, 1};
    const int haloNode[2] = {1, 3};
    const int haloOff[3] = {0, 2, 3};
    const int haloPos[3] = {0, 2, 1};
    be->matrix_set_halo(X, 3, packNode, 2, haloNode, haloOff, haloPos);
  }

  void faces(Backend* be, Matrix* X) const
  {
    const int gOff[3] = {0, 2, 3};
    const int gNode[3] = {4, 4, 0};
    const int sOff[3] = {0, 1, 3};
    const int sNode[3] = {2, 3, 4};
    const double gVal[6] = {0.5, 0.25, -0.5, 1.5, 2.0, 0.125};
    const double sVal[6] = {0.75, -0.25, 1.25, 0.5, -1.0, 3.0};
    be->matrix_set_faces(X, 2, 2, gOff, gNode, gVal, sOff, sNode, sVal);
  }

  void make(Backend* be)
  {
    matrix_only(be);
    g = be->vec_create(A, 4);
    k = be->vec_create(A, 3);
    std::uint64_t state = seed_of(501);
    for (size_t j = 0; j < 7; j++) {
      const std::vector<double> h = random_vector(len, state);
      be->vec_upload(A, (j < 4) ? g + j * len : k + (j - 4) * len, h.data());
    }
  }
};

//----------------
// test_refusals
//----------------
// What every operation has to refuse: vectors that are not vectors of the
// matrix, outputs that overlap inputs, matrices that are not matrices of
// the back end.
//
void test_refusals(Pass& pass)
{
  Backend* be = pass.be;
  std::vector<double> host(64, 0.5);
  const std::vector<Operation> ops = operations(host);
  Setup s;
  s.make(be);
  const Matrix* A = s.A;
  const size_t len = s.len;
  double* g = s.g;
  double* k = s.k;

  // Vectors of another length: 20 values instead of 15. Three of them are
  // as long as four of the others, so that only their length is wrong.
  const HostMatrix N = make_matrix(4, 5, 4, 2, 1000, seed_of(502));
  Matrix* B = be->matrix_create(N.dof, N.nNo, N.mynNo, N.nnz, N.rowPtr.data(), N.colPtr.data());
  double* other = be->vec_create(B, 3);
  double* gone = be->vec_create(A, 2);
  be->vec_destroy(gone);

  for (const Operation& op : ops) {
    accepted(std::string(op.name) + ", " + pass.tag + ": accepted with vectors of the matrix",
        [&]() { op.call(be, A, g, k); });
  }

  struct Bad
  {
    const char* name;
    const char* part;
    double* handle;
    bool hostOnly;  // on a device two blocks may touch
    int needs;      // only for arguments that read this many vectors
  };
  const Bad bads[] = {
      {"a null handle", "null", nullptr, false, 1},
      {"a destroyed vector", "", gone, false, 1},
      {"a vector made for a matrix with vectors of another length", "length", other, false, 1},
      {"a handle one value into a vector", "whole", g + 1, false, 1},
      {"the handle one vector past the end of a block", "", g + 4 * len, true, 1},
      {"the last vector of a block, where two vectors are read", "", g + 3 * len, false, 2},
  };
  for (const Operation& op : ops) {
    for (int slot = 0; slot < op.vectors; slot++) {
      const int reads = (slot == 0) ? op.firstCount : 1;
      const std::string which = (op.vectors == 1) ? "the vector" : (slot == 0 ? "the first vector" : "the second vector");
      for (const Bad& bad : bads) {
        if ((bad.hostOnly && pass.cuda) || bad.needs > reads) {
          continue;
        }
        double* a = (slot == 0) ? bad.handle : g;
        double* b = (slot == 1) ? bad.handle : k;
        refused(pass, op.name, bad.part, std::string(op.name) + ": " + bad.name + " as " + which + " is refused",
            [&]() { op.call(be, A, a, b); });
      }
    }
  }

  // An output vector must not overlap an input vector.
  for (const Operation& op : ops) {
    if (op.vectors != 2) {
      continue;
    }
    const std::string name = op.name;
    if (!op.overlap) {
      accepted(name + ", " + pass.tag + ": the same vector twice is accepted (both are read)", [&]() {
        op.call(be, A, g, g);
        op.call(be, A, g, g + len);
      });
    } else if (op.firstCount == 1) {
      refused(pass, op.name, "overlap", name + ": the same vector as input and as output is refused",
          [&]() { op.call(be, A, g, g); });
      accepted(name + ", " + pass.tag + ": neighbouring vectors of one block as input and output are accepted", [&]() {
        op.call(be, A, g, g + len);
        op.call(be, A, g + len, g);
      });
    } else {
      refused(pass, op.name, "overlap", name + ": an output that is the first of the vectors read is refused",
          [&]() { op.call(be, A, g, g); });
      refused(pass, op.name, "overlap", name + ": an output that is the last of the vectors read is refused",
          [&]() { op.call(be, A, g, g + len); });
      accepted(name + ", " + pass.tag + ": an output right after or right before the vectors read is accepted", [&]() {
        op.call(be, A, g, g + 2 * len);
        op.call(be, A, g + len, g);
      });
    }
  }

  // Numbers of vectors and host arrays.
  refused(pass, "mdot", "invalid number of vectors -1", "mdot: -1 vectors are refused",
      [&]() { be->mdot(A, g, -1, k, host.data()); });
  refused(pass, "mdot", "null", "mdot: a null array for the results is refused", [&]() { be->mdot(A, g, 2, k, nullptr); });
  refused(pass, "maxpy", "invalid number of vectors -1", "maxpy: -1 vectors are refused",
      [&]() { be->maxpy(A, g, -1, host.data(), k); });
  refused(pass, "maxpy", "null", "maxpy: a null array of coefficients is refused",
      [&]() { be->maxpy(A, g, 2, nullptr, k); });
  refused(pass, "vec_upload", "null", "vec_upload: a null host array is refused", [&]() { be->vec_upload(A, g, nullptr); });
  refused(pass, "vec_download", "null", "vec_download: a null host array is refused",
      [&]() { be->vec_download(A, nullptr, g); });
  accepted("mdot and maxpy, " + pass.tag + ": no vectors and null host arrays are accepted", [&]() {
    be->mdot(A, g, 0, k, nullptr);
    be->maxpy(A, g, 0, nullptr, k);
  });
  refused(pass, "mdot", "", "mdot: five vectors from a block of four are refused",
      [&]() { be->mdot(A, g, 5, k, host.data()); });
  refused(pass, "maxpy", "", "maxpy: four vectors from a block of three are refused",
      [&]() { be->maxpy(A, k, 4, host.data(), g); });
  accepted("mdot and maxpy, " + pass.tag + ": all vectors of a block are accepted", [&]() {
    be->mdot(A, g, 4, k, host.data());
    be->maxpy(A, k, 3, host.data(), g);
  });

  // Matrices that are not matrices of this back end.
  {
    const StructureCase ok;
    Matrix* destroyed = be->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    be->matrix_destroy(destroyed);
    std::unique_ptr<Backend> otherBackend(make_backend(pass));
    Setup foreign;
    foreign.matrix_only(otherBackend.get());
    struct BadMatrix
    {
      const char* name;
      const Matrix* X;
    };
    const BadMatrix matrices[] = {{"a null matrix", nullptr}, {"a destroyed matrix", destroyed},
        {"the matrix of another back end", foreign.A}};
    for (const BadMatrix& bad : matrices) {
      for (const Operation& op : ops) {
        refused(pass, op.name, "matrix", std::string(op.name) + ": " + bad.name + " is refused",
            [&]() { op.call(be, bad.X, g, k); });
      }
      Matrix* X = const_cast<Matrix*>(bad.X);
      refused(pass, "vec_len", "matrix", std::string("vec_len: ") + bad.name + " is refused", [&]() { be->vec_len(X); });
      refused(pass, "vec_create", "matrix", std::string("vec_create: ") + bad.name + " is refused",
          [&]() { be->vec_destroy(be->vec_create(X, 1)); });
      refused(pass, "matrix_set_values", "matrix", std::string("matrix_set_values: ") + bad.name + " is refused",
          [&]() { s.values(be, X); });
      refused(pass, "matrix_set_halo", "matrix", std::string("matrix_set_halo: ") + bad.name + " is refused",
          [&]() { s.halo(be, X); });
      refused(pass, "matrix_set_faces", "matrix", std::string("matrix_set_faces: ") + bad.name + " is refused",
          [&]() { s.faces(be, X); });
    }
    otherBackend->shutdown();
  }

  be->vec_destroy(other);
  be->vec_destroy(k);
  be->vec_destroy(g);
  be->matrix_destroy(B);
  be->matrix_destroy(s.A);
}

//-----------------
// test_too_large
//-----------------
// Requests for more vectors than there can be, and that the back end is
// as it was afterwards.
//
void test_too_large(Pass& pass)
{
  Backend* be = pass.be;
  const std::string tag = ", " + pass.tag;
  const HostMatrix M = make_matrix(3, 5, 4, 2, 1000, seed_of(600));
  Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
  const size_t len = be->vec_len(A);
  const size_t top = std::numeric_limits<size_t>::max();
  const MemoryUse before = be->memory_use();

  // That the error of these two names the back end is checked once, with
  // the recording runtime.
  check_throws([&]() { be->vec_destroy(be->vec_create(A, top)); }, "[fsils_dev|vec_create|does not fit",
      "vec_create: 2^64-1 vectors, whose values 64 bits cannot count, are refused" + tag);
  check_throws([&]() { be->vec_destroy(be->vec_create(A, static_cast<size_t>(1) << 59)); },
      "[fsils_dev|vec_create|does not fit", "vec_create: 2^59 vectors, whose bytes 64 bits cannot count, are refused" + tag);

  // 2^61 bytes: 64 bits can count them, no machine has them.
  const std::string name = "vec_create: more vectors than any memory holds are refused";
  bool run = true;
#if defined(FSILS_DEV_TEST_ASAN)
  const char* asan = std::getenv("ASAN_OPTIONS");
  if (asan == nullptr || std::string(asan).find("allocator_may_return_null=1") == std::string::npos) {
    not_run(name + tag, "the address sanitizer ends the program at an allocation that fails; run with "
        "ASAN_OPTIONS=allocator_may_return_null=1 to include this check");
    run = false;
  }
#endif
  if (run) {
    refused(pass, "vec_create", "", name,
        [&]() { be->vec_destroy(be->vec_create(A, (static_cast<size_t>(1) << 58) / len)); });
  }
  const MemoryUse now = be->memory_use();
  check(now.vectors == before.vectors && now.matrices == before.matrices && now.work == before.work,
      "memory_use" + tag + ": refused requests for vectors leave no device memory behind");

  // Everything still works.
  {
    std::uint64_t state = seed_of(601);
    Mirror v(be, A, 3, state);
    const double a = random_value(state);
    be->axpy(A, a, v.vec(0), v.vec(2));
    for (size_t t = 0; t < len; t++) {
      v.host(2)[t] = v.host(2)[t] + a * v.host(0)[t];
    }
    v.same(pass, "axpy after refused requests for vectors", "new vectors are made and used as before");
    const double got = be->dot(A, v.vec(0), v.vec(1));
    const double ref = reference_dot(pass, v.host(0), v.host(1), M.owned());
    compare(pass, "dot after refused requests for vectors", "the reduction works as before", &ref, &got, 1);
  }
  be->matrix_destroy(A);
}

//-------------------
// test_handle_fault
//-------------------
// Host back end: a handle is not an address. Host code that reads through
// one must be stopped by the operating system, as it would be with a GPU.
// A child process does the read.
//
void test_handle_fault(Pass& pass)
{
  const std::string name = "host code that reads through a device handle is stopped by the operating system, " + pass.tag;
#if defined(FSILS_DEV_TEST_POSIX)
  Backend* be = pass.be;
  const HostMatrix M = make_matrix(3, 5, 4, 2, 1000, seed_of(700));
  Matrix* A = be->matrix_create(M.dof, M.nNo, M.mynNo, M.nnz, M.rowPtr.data(), M.colPtr.data());
  double* d = be->vec_create(A, 1);
  be->vec_zero(A, d);
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t child = fork();
  if (child == 0) {
    // The child does nothing but the read: no output, no MPI, no exit
    // handlers. It has to die of the signal itself, also where MPI or a
    // sanitizer has installed a handler, and without leaving a core file.
    struct rlimit none;
    none.rlim_cur = 0;
    none.rlim_max = 0;
    setrlimit(RLIMIT_CORE, &none);
    signal(SIGSEGV, SIG_DFL);
    signal(SIGBUS, SIG_DFL);
    const volatile double* p = d;
    const double value = *p;
    _exit(value == 0.0 ? 0 : 1);
  }
  if (child < 0) {
    not_run(name, "this process cannot fork");
  } else {
    int status = 0;
    pid_t ended = waitpid(child, &status, 0);
    while (ended < 0 && errno == EINTR) {
      ended = waitpid(child, &status, 0);
    }
    const bool killed = ended == child && WIFSIGNALED(status) && (WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS);
    std::string detail = "the child could not be waited for";
    if (ended == child && WIFSIGNALED(status)) {
      detail = "the child was ended by signal " + num(WTERMSIG(status));
    } else if (ended == child && WIFEXITED(status)) {
      detail = "the child read a value and ended with status " + num(WEXITSTATUS(status));
    }
    check(killed, name, detail);
  }
  be->vec_destroy(d);
  be->matrix_destroy(A);
#else
  not_run(name, "this system has no fork");
#endif
}

//-------------------
// test_host_handles
//-------------------
// Host back end: the handles are numbered in steps of whole pages, one block
// after the other, so that here, and only here, a test can name the handle
// of a device array that is not a vector, and can make blocks that would
// touch if the gap between two blocks were not there.
//
void test_host_handles(Pass& pass)
{
  const std::string tag = ", " + pass.tag;
  std::unique_ptr<Backend> owner(make_backend(pass));
  Backend* be = owner.get();
  const StructureCase ok;
  // A matrix without nodes has no arrays, and its vectors are blocks of one
  // value: the block made next, the first array of matrix A, has the handle
  // two pages after such a vector.
  Matrix* E = be->matrix_create(3, 0, 0, 0, nullptr, nullptr);
  double* probe = be->vec_create(E, 1);
  Matrix* A = be->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
  double* inner = reinterpret_cast<double*>(reinterpret_cast<std::uintptr_t>(probe) + 2 * HOST_HANDLE_PAGE);
  const MemoryUse before = be->memory_use();
  refused(pass, "vec_destroy", "", "vec_destroy: the handle of an array of a matrix, which is no vector, is refused",
      [&]() { be->vec_destroy(inner); });
  refused(pass, "vec_zero", "", "vec_zero: the handle of an array of a matrix is refused as a vector",
      [&]() { be->vec_zero(A, inner); });
  // For vectors without values the text of the refusal shows that the
  // handle is one of this back end: the array is long enough for them, and
  // a handle the back end does not know is refused with other words.
  refused(pass, "vec_zero", "was not made for a matrix",
      "vec_zero: the handle of an array of a matrix is refused as a vector without values", [&]() { be->vec_zero(E, inner); });
  refused(pass, "vec_zero", "is not a device vector of this back end",
      "vec_zero: the handle one page before the first array of a matrix, which is in the gap after the block before it, "
      "is refused as unknown", [&]() { be->vec_zero(E, reinterpret_cast<double*>(reinterpret_cast<std::uintptr_t>(inner) - HOST_HANDLE_PAGE)); });
  MemoryUse now = be->memory_use();
  check(now.matrices == before.matrices && before.matrices == 412, "memory_use" + tag
      + ": the arrays of the matrix are still there after their handle was refused as a vector",
      num(now.matrices) + " bytes");
  accepted("matrix_destroy" + tag + ": the matrix whose array was refused as a vector is destroyed without an error", [&]() {
    be->matrix_destroy(A);
    be->vec_destroy(probe);
    be->matrix_destroy(E);
  });

  // Vectors of 512 values are one page each.
  std::vector<int> rowPtr(256);
  for (size_t i = 0; i < 128; i++) {
    rowPtr[2 * i] = 0;
    rowPtr[2 * i + 1] = -1;
  }
  Matrix* P = be->matrix_create(4, 128, 128, 0, rowPtr.data(), nullptr);
  double* a = be->vec_create(P, 1);
  double* b = be->vec_create(P, 1);
  double* c = be->vec_create(P, 2);
  check(b != a + 512 && c != b + 512 && a != b + 512 && a != c + 1024, "vec_create" + tag
      + ": blocks of exactly one page do not touch (the handle after a block is not the next block)");
  refused(pass, "vec_zero", "", "vec_zero: the handle one vector past a block of exactly one page is refused",
      [&]() { be->vec_zero(P, a + 512); });
  refused(pass, "vec_zero", "", "vec_zero: the handle two vectors past the start of a block of exactly two pages is refused",
      [&]() { be->vec_zero(P, c + 1024); });

  // Vectors of 1023 values end one value before the end of their second
  // page. The handle one value past such a block is the smallest step by
  // which a handle can run past its block: it must not be the next block.
  std::vector<int> rowPtr3(2 * 341);
  for (size_t i = 0; i < 341; i++) {
    rowPtr3[2 * i] = 0;
    rowPtr3[2 * i + 1] = -1;
  }
  Matrix* Q = be->matrix_create(3, 341, 341, 0, rowPtr3.data(), nullptr);
  double* p = be->vec_create(Q, 1);
  double* q = be->vec_create(Q, 1);
  check(q != p + 1023 && q != p + 1024, "vec_create" + tag
      + ": the block after one that ends one value before a page boundary starts neither at its end nor one value later");
  refused(pass, "vec_zero", "",
      "vec_zero: the handle one value past a block that ends one value before a page boundary is refused",
      [&]() { be->vec_zero(Q, p + 1024); });
  accepted("shutdown" + tag + ": the back end of the handle checks", [&]() { be->shutdown(); });
}

//-------------------
// test_two_backends
//-------------------
// Two back ends of one kind in one process: what one of them made is
// nothing to the other. The first is used before the second is made, and
// both make the same things: handles that a back end numbered by itself
// would be the same in both.
//
void test_two_backends(Pass& pass)
{
  const std::string tag = ", " + pass.tag;
  const StructureCase ok;
  std::unique_ptr<Backend> first(make_backend(pass));
  Matrix* A1 = first->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
  double* v1 = first->vec_create(A1, 2);
  std::unique_ptr<Backend> second(make_backend(pass));
  Matrix* A2 = second->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
  double* v2 = second->vec_create(A2, 2);
  check(v1 != v2, "vec_create" + tag + ": two back ends that are alive do not hand out the same handle");
  const size_t len = first->vec_len(A1);
  std::vector<double> values(len), back(len, 0.0), kept(len, 0.0);
  for (size_t i = 0; i < len; i++) {
    values[i] = 1.5 + 0.125 * static_cast<double>(i);
  }
  first->vec_upload(A1, v1, values.data());
  refused(pass, "vec_zero", "is not a device vector of this back end", "vec_zero: the vector of another back end is refused",
      [&]() { second->vec_zero(A2, v1); });
  refused(pass, "vec_zero", "is not a device vector of this back end",
      "vec_zero: the vector of a back end that was made later is refused", [&]() { first->vec_zero(A1, v2); });
  refused(pass, "vec_destroy", "", "vec_destroy: the vectors of another back end are refused", [&]() { second->vec_destroy(v1); });
  accepted("vec_download" + tag + ": a back end still reads its vector after another one refused it",
      [&]() { first->vec_download(A1, kept.data(), v1); });
  check(kept == values, "vec_download" + tag + ": a vector that another back end refused holds what was sent to it before");
  accepted("vec_upload, vec_download" + tag + ": a back end still works with its vectors after another one refused them", [&]() {
    first->vec_upload(A1, v1 + len, values.data());
    first->vec_download(A1, back.data(), v1 + len);
  });
  check(back == values, "vec_download" + tag + ": and the vector after it takes and gives values");
  accepted("shutdown" + tag + ": the two back ends shut down one after the other", [&]() {
    first->shutdown();
    second->shutdown();
  });
}

//-----------------------
// test_backends_in_turn
//-----------------------
// Host back ends one after the other, none alive in between, as finalize()
// and a later solve make them: what the first handed out is nothing to the
// one made after it. To be called where no host back end is alive. (Not for
// the CUDA back end: its handles are addresses, and a device may give an
// address that was freed to the next back end.)
//
void test_backends_in_turn()
{
  const StructureCase ok;
  Pass pass;
  pass.tag = "FSILS order";
  double* gone = nullptr;
  {
    std::unique_ptr<Backend> first(make_backend(pass));
    Matrix* A = first->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    gone = first->vec_create(A, 2);
  }
  std::unique_ptr<Backend> second(make_backend(pass));
  Matrix* A = second->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
  double* v = second->vec_create(A, 2);
  check(v != gone, "vec_create: a host back end made after another was destroyed does not hand out its handles again");
  refused("host", "vec_zero", "is not a device vector of this back end",
      "vec_zero: the vector of a host back end that was destroyed is refused by the next", [&]() { second->vec_zero(A, gone); });
  accepted("shutdown: the host back end that was made after another", [&]() { second->shutdown(); });
}

//==============================
// Back ends of their own: life
//==============================

//------------------
// test_bookkeeping
//------------------
// name, describe, memory_use, counters, sync, shutdown and the destructor,
// each on a back end made for the purpose.
//
void test_bookkeeping(Pass& pass)
{
  const std::string tag = ", " + pass.tag;
  std::vector<double> host(64, 0.5);
  const std::vector<Operation> ops = operations(host);
  const std::string kind = pass.cuda ? "cuda" : "host";

  // A new back end, and the device memory of a known sequence of requests.
  {
    std::unique_ptr<Backend> owner(make_backend(pass));
    Backend* be = owner.get();
    check(std::string(be->name()) == kind, "name" + tag + ": '" + kind + "'", be->name());
    Counters c = be->counters();
    check(c.launches == 0 && c.syncs == 0 && c.uploads == 0 && c.downloads == 0, "counters" + tag
        + ": a new back end has counted nothing");
    MemoryUse m = be->memory_use();
    check(m.vectors == 0 && m.matrices == 0 && m.work == 0, "memory_use" + tag + ": a new back end holds no device memory");
    std::string line = be->describe();
    check(!line.empty() && line.find('\n') == std::string::npos, "describe" + tag + ": one line", line);
    check(line.find("0 bytes vectors") != std::string::npos && line.find("0 bytes matrices") != std::string::npos
        && line.find("0 bytes work") != std::string::npos, "describe" + tag
        + ": says that no device memory is in use", line);
    if (!pass.cuda) {
      check(line.find("host") != std::string::npos && (line.find("CUDA grid") != std::string::npos) == pass.grid
          && (line.find("FSILS") != std::string::npos) == !pass.grid
          && (line.find("descending") != std::string::npos) == pass.reverse,
          "describe" + tag + ": names the host back end, its order of summation and the order of its threads", line);
    }

    const StructureCase ok;  // 4 nodes, 5 blocks; 3 unknowns
    const std::vector<double> val(45, 0.5);
    Matrix* A = be->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data());
    be->matrix_set_values(A, val.data());
    const size_t len = be->vec_len(A);
    double* u = be->vec_create(A, 7);
    for (size_t j = 0; j < 7; j++) {
      be->vec_zero(A, u + j * len);
    }
    double* w = u + 6 * len;
    auto memory = [&](const size_t vectors, const size_t matrices, const size_t work, const std::string& name) {
      const MemoryUse now = be->memory_use();
      return check(now.vectors == vectors && now.matrices == matrices && now.work == work, "memory_use" + tag + ": " + name,
          num(now.vectors) + " bytes of vectors, " + num(now.matrices) + " of matrices, "
          + num(now.work) + " of work; expected " + num(vectors) + ", " + num(matrices) + ", " + num(work));
    };
    memory(672, 412, 0,
        "a matrix of 4 nodes and 5 blocks is 412 bytes, 7 vectors of 12 values are 672 bytes, no work memory yet");

    // Partial sums: one per segment here (9 owned values are one block).
    // A work buffer that has to grow is released and made twice as large
    // at least; it never shrinks.
    double out[8];
    be->dot(A, u, w);
    memory(672, 412, 8, "after a dot product the work memory holds one partial sum");
    be->mdot(A, u, 3, w, out);
    memory(672, 412, 24, "after mdot with 3 vectors it holds 3 partial sums, and the buffer of one sum was released");
    be->mdot(A, u, 2, w, out);
    memory(672, 412, 24, "mdot with 2 vectors uses the buffer of 3");
    be->mdot(A, u, 4, w, out);
    memory(672, 412, 48, "mdot with 4 vectors: the buffer grows to twice its size, 6 sums");
    be->mdot(A, u, 6, w, out);
    memory(672, 412, 48, "mdot with 6 vectors uses the buffer of 6");
    const double coef[5] = {0.5, 0.25, 2.0, -1.0, 0.125};
    be->maxpy(A, u, 1, coef, w);
    memory(672, 412, 56, "maxpy with 1 vector adds a buffer of one coefficient");
    be->maxpy(A, u, 2, coef, w);
    memory(672, 412, 64, "maxpy with 2 vectors: 2 coefficients");
    be->maxpy(A, u, 3, coef, w);
    memory(672, 412, 80, "maxpy with 3 vectors: the buffer grows to twice its size, 4 coefficients");
    be->maxpy(A, u, 4, coef, w);
    memory(672, 412, 80, "maxpy with 4 vectors uses the buffer of 4");
    be->maxpy(A, u, 5, coef, w);
    memory(672, 412, 112, "maxpy with 5 vectors: 8 coefficients");
    line = be->describe();
    check(line.find("672 bytes vectors") != std::string::npos && line.find("412 bytes matrices") != std::string::npos
        && line.find("112 bytes work") != std::string::npos && line.find('\n') == std::string::npos,
        "describe" + tag + ": says how much device memory vectors, matrices and work buffers take", line);

    const int packNode[2] = {1, 2};
    const int haloNode[2] = {2, 1};
    const int haloOff[3] = {0, 1, 2};
    const int haloPos[2] = {1, 0};
    be->matrix_set_halo(A, 2, packNode, 2, haloNode, haloOff, haloPos);
    memory(672, 448, 160,
        "halo lists of 2 positions for 2 nodes: 9 integers of matrix memory, a buffer of 6 values of work memory");
    {
      const int gOff[3] = {0, 2, 3};
      const int gNode[3] = {3, 3, 0};
      const int sOff[3] = {0, 1, 3};
      const int sNode[3] = {1, 2, 3};
      const double gVal[6] = {0.5, 0.25, -0.5, 1.5, 2.0, 0.125};
      const double sVal[6] = {0.75, -0.25, 1.25, 0.5, -1.0, 3.0};
      be->matrix_set_faces(A, 2, 2, gOff, gNode, gVal, sOff, sNode, sVal);
      const MemoryUse now = be->memory_use();
      check(now.vectors == 672 && now.matrices >= 448 + 6 * 4 + 12 * 8 && now.work > 160, "memory_use" + tag
          + ": faces add their lists to the matrix memory and a buffer to the work memory",
          num(now.matrices) + " bytes of matrices, " + num(now.work) + " of work");
    }
    c = be->counters();
    check(c.launches == 17 && c.downloads == 5 && c.syncs == 0, "counters" + tag
        + ": 7 fills, 5 reductions and 5 updates are 17 launches and 5 downloads; no waits without Options::sync",
        num(c.launches) + " launches, " + num(c.downloads) + " downloads, " + num(c.syncs) + " waits");

    be->matrix_destroy(A);
    memory(672, 0, 112,
        "a destroyed matrix gives back its lists, its values and its buffers; the buffers of the back end stay");
    be->vec_destroy(u);
    memory(0, 0, 112, "destroyed vectors give back their memory");

    accepted("sync" + tag + ": accepted", [&]() { be->sync(); });
    be->sync();
    c = be->counters();
    check(c.syncs == 2 && c.launches == 17, "counters" + tag + ": two calls of sync() are two waits and no launch");

    accepted("shutdown" + tag + ": accepted", [&]() { be->shutdown(); });
    memory(0, 0, 0, "after shutdown no device memory is held");
    accepted("destructor" + tag + ": after shutdown", [&]() { owner.reset(); });
  }

  // What every operation counts, without and with Options::sync.
  for (int sync = 0; sync <= 1; sync++) {
    const std::string mode = sync ? ", Options::sync" : ", no Options::sync";
    std::unique_ptr<Backend> owner(make_backend(pass, sync != 0));
    Backend* be = owner.get();
    Setup s;
    s.make(be);
    Meter m(be);
    for (const Operation& op : ops) {
      op.call(be, s.A, s.g, s.k);
      m.advanced(op.launches, op.uploads, op.downloads, sync ? op.launches : 0,
          std::string("counters, ") + op.name + mode + tag
          + ": launches, copies to the device, copies to the host, and a wait for every launch only with Options::sync");
    }
    const Counters c = be->counters();
    check(sync ? (c.syncs == c.launches && c.launches > 0) : (c.syncs == 0), "counters" + mode + tag
        + (sync ? ": the back end has waited after every launch" : ": the back end has not waited"),
        num(c.syncs) + " waits, " + num(c.launches) + " launches");
    be->sync();
    m.advanced(0, 0, 0, 1, "counters, sync" + mode + tag + ": one wait, nothing else");
    if (sync) {
      const std::string line = be->describe();
      check(!line.empty() && line.find('\n') == std::string::npos, "describe" + mode + tag + ": one line", line);
    }
    // The destructor releases what was not destroyed.
    accepted("destructor" + mode + tag + ": without shutdown, with a matrix and vectors that were not destroyed",
        [&]() { owner.reset(); });
  }

  // shutdown() with a matrix and vectors alive; everything afterwards.
  {
    std::unique_ptr<Backend> owner(make_backend(pass));
    Backend* be = owner.get();
    Setup s;
    s.make(be);
    be->dot(s.A, s.g, s.k);
    MemoryUse m = be->memory_use();
    check(m.vectors > 0 && m.matrices > 0 && m.work > 0, "memory_use" + tag
        + ": vectors, matrices and work buffers are held before shutdown");
    accepted("shutdown" + tag + ": accepted with a matrix and vectors that were not destroyed", [&]() { be->shutdown(); });
    m = be->memory_use();
    check(m.vectors == 0 && m.matrices == 0 && m.work == 0, "shutdown" + tag
        + ": all device memory is released, also what the caller left",
        num(m.vectors) + ", " + num(m.matrices) + ", " + num(m.work) + " bytes are left");
    for (const Operation& op : ops) {
      refused(kind, op.name, "shut down", std::string(op.name) + ": refused after shutdown" + tag,
          [&]() { op.call(be, s.A, s.g, s.k); });
    }
    const StructureCase ok;
    refused(kind, "matrix_create", "shut down", "matrix_create: refused after shutdown" + tag,
        [&]() { be->matrix_create(3, ok.nNo, ok.mynNo, ok.nnz, ok.rowPtr.data(), ok.colPtr.data()); });
    refused(kind, "matrix_destroy", "shut down", "matrix_destroy: refused after shutdown" + tag,
        [&]() { be->matrix_destroy(s.A); });
    refused(kind, "matrix_destroy", "shut down", "matrix_destroy of null: refused after shutdown" + tag,
        [&]() { be->matrix_destroy(nullptr); });
    refused(kind, "matrix_set_values", "shut down", "matrix_set_values: refused after shutdown" + tag,
        [&]() { s.values(be, s.A); });
    refused(kind, "matrix_set_halo", "shut down", "matrix_set_halo: refused after shutdown" + tag,
        [&]() { s.halo(be, s.A); });
    refused(kind, "matrix_set_faces", "shut down", "matrix_set_faces: refused after shutdown" + tag,
        [&]() { s.faces(be, s.A); });
    refused(kind, "vec_len", "shut down", "vec_len: refused after shutdown" + tag, [&]() { be->vec_len(s.A); });
    refused(kind, "vec_create", "shut down", "vec_create: refused after shutdown" + tag, [&]() { be->vec_create(s.A, 1); });
    refused(kind, "vec_destroy", "shut down", "vec_destroy: refused after shutdown" + tag, [&]() { be->vec_destroy(s.g); });
    refused(kind, "vec_destroy", "shut down", "vec_destroy of null: refused after shutdown" + tag,
        [&]() { be->vec_destroy(nullptr); });
    refused(kind, "sync", "shut down", "sync: refused after shutdown" + tag, [&]() { be->sync(); });
    accepted("name, describe, device, memory_use, counters" + tag + ": still answer after shutdown", [&]() {
      const std::string line = std::string(be->name()) + be->describe() + be->device();
      const MemoryUse now = be->memory_use();
      const Counters c = be->counters();
      if (line.empty() || now.vectors != 0 || c.launches == 0) {
        throw std::runtime_error("unexpected answers");
      }
    });
    // "a further shutdown() does nothing"
    accepted("shutdown" + tag + ": a second call is accepted", [&]() { be->shutdown(); });
    m = be->memory_use();
    check(m.vectors == 0 && m.matrices == 0 && m.work == 0, "shutdown" + tag + ": a second call does no harm");
    accepted("destructor" + tag + ": after shutdown with a matrix and vectors that were not destroyed",
        [&]() { owner.reset(); });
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
      {4, 523270, 523264, 1, 20, true}, {4, 523270, 523265, 1, 20, true}, {4, 524300, 524289, 1, 20, true},
      {3, 699060, 699051, 1, 20, true},
  };
  std::uint64_t use = 1000;
  for (const Shape& s : shapes) {
    const HostMatrix M = make_matrix(s.dof, s.nNo, s.mynNo, s.rowBlocks, s.fill, seed_of(use++));
    group(pass, "operations, " + M.tag, [&]() { test_operations(pass, M, s.big, seed_of(use++)); });
  }
  group(pass, "mdot, 251 vectors", [&]() { test_mdot_many(pass); });
  group(pass, "halo", [&]() { test_halo(pass); });
  group(pass, "coupled faces", [&]() { test_faces(pass); });
  group(pass, "refusals", [&]() { test_refusals(pass); });
  group(pass, "requests that are too large", [&]() { test_too_large(pass); });
  if (!pass.cuda) {
    group(pass, "handles", [&]() { test_handle_fault(pass); });
    group(pass, "handles of the host back end", [&]() { test_host_handles(pass); });
  }
  group(pass, "two back ends", [&]() { test_two_backends(pass); });
  group(pass, "bookkeeping", [&]() { test_bookkeeping(pass); });

  check(pass.reductionsOrderShows >= 100, "reductions, " + pass.tag
      + ": the data of the test tell the order of FSILS from the order of a grid", num(pass.reductionsOrderShows) + " of "
      + num(pass.reductions) + " sums differ in their bits");

  // The back end of the pass has destroyed all it made.
  {
    Backend* be = pass.be;
    const MemoryUse m = be->memory_use();
    check(m.vectors == 0 && m.matrices == 0, "memory_use, " + pass.tag
        + ": after all matrices and vectors of the pass were destroyed only work buffers are held",
        num(m.vectors) + " bytes of vectors, " + num(m.matrices) + " of matrices");
    accepted("shutdown, " + pass.tag + ": the back end of the pass shuts down without an error", [&]() { be->shutdown(); });
    const MemoryUse none = be->memory_use();
    check(none.vectors == 0 && none.matrices == 0 && none.work == 0, "shutdown, " + pass.tag
        + ": the work buffers are released too");
  }
}

//-------------------
// same_when_reversed
//-------------------
// Options::reverse: "No result may depend on it". The results of the two
// passes, which each compared with the references, compared with each
// other.
//
void same_when_reversed(const Pass& ascending, const Pass& descending)
{
  const std::string name = "order of the threads, " + ascending.tag
      + ": every result of the run in descending order has the bits of the run in ascending order";
  if (ascending.results.size() != descending.results.size()) {
    check(false, name, num(ascending.results.size()) + " results against " + num(descending.results.size()));
    return;
  }
  size_t differ = 0;
  std::string first;
  for (size_t i = 0; i < ascending.results.size(); i++) {
    if (ascending.results[i] != descending.results[i]) {
      if (differ == 0) {
        first = ascending.results[i].first;
      }
      differ++;
    }
  }
  check(differ == 0 && !ascending.results.empty(), name, num(differ) + " of " + num(ascending.results.size())
      + " results differ" + (differ > 0 ? ", the first is: " + first : ""));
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
  test_templates();
  test_far_kernels();
  test_registry();
  test_spy();

  // The CUDA back end is one back end; a GPU adds up in the order of its
  // grid. If it cannot be made there is nothing to test.
  if (args.backend == "cuda") {
    Pass pass;
    pass.tag = "cuda";
    pass.cuda = true;
    pass.grid = true;
    std::unique_ptr<Backend> be;
    try {
      be.reset(make_backend(pass));
    } catch (const std::exception& e) {
      check(false, "make_cuda_backend: the CUDA back end can be made", e.what());
      return;
    }
    // Which device this process uses: every process says so, for a look at
    // how a run is spread over the devices of its nodes.
    std::printf("[rank %d] part 1 runs on: %s\n", rank, be->describe().c_str());
    std::fflush(stdout);
    // The device of the back end is one of those this process can see, and
    // the line of the back end names it.
    {
      const std::string device = be->device();
      std::string seen;
      try {
        seen = fsils_dev::cuda_visible_devices();
      } catch (const std::exception& e) {
        seen = std::string("cuda_visible_devices() failed: ") + e.what();
      }
      check(!device.empty() && device.find('\n') == std::string::npos && ("\n" + seen).find("\n" + device + "\n") != std::string::npos,
          "device(), cuda: what the back end gives for its device is one of the lines of cuda_visible_devices()",
          "device: " + device + " / seen: " + seen);
      check(!device.empty() && be->describe().find(device) != std::string::npos, "describe(), cuda: the line names the device as device() does",
          be->describe());
    }
    pass.be = be.get();
    run_backend_pass(pass);
    accepted("destructor, cuda: the back end of the pass", [&]() { be.reset(); });
  } else {
#ifndef FSILS_DEV_HAVE_CUDA
    check_throws([]() { delete fsils_dev::make_cuda_backend(Options()); }, "[fsils_dev cuda]",
        "make_cuda_backend: in a build without CUDA it throws an error of the CUDA back end");
    check_throws([]() { fsils_dev::cuda_visible_devices(); }, "[fsils_dev cuda]|built without the CUDA back end",
        "cuda_visible_devices: in a build without CUDA it throws the error of make_cuda_backend");
#endif
    // The host back end with each of its four option sets.
    std::vector<Pass> passes(4);
    for (size_t k = 0; k < 4; k++) {
      Pass& pass = passes[k];
      pass.grid = (k / 2 == 1);
      pass.reverse = (k % 2 == 1);
      pass.tag = std::string(pass.grid ? "grid order" : "FSILS order") + (pass.reverse ? ", reversed" : "");
      std::unique_ptr<Backend> be(make_backend(pass));
      check(be->device().empty(), "device(), " + pass.tag + ": the host back end has no device", be->device());
      pass.be = be.get();
      run_backend_pass(pass);
      pass.be = nullptr;
      accepted("destructor, " + pass.tag + ": the back end of the pass", [&]() { be.reset(); });
    }
    same_when_reversed(passes[0], passes[1]);
    same_when_reversed(passes[2], passes[3]);
    test_backends_in_turn();
  }

  std::printf("[rank %d] part 1: %zu of %zu comparisons with the reference were exact to the last bit\n", rank, n_exact,
      n_compared);
  std::fflush(stdout);
}

};
